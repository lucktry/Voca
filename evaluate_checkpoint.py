"""Evaluate saved VOCA weights on every paired frame of a held-out split."""

import argparse
from pathlib import Path

import numpy as np

from config_parser import read_config
from utils.data_handler import DataHandler
from utils.losses import reconstruction_loss
from utils.tf_compat import tf


def score(data, indices, cfg, checkpoint):
    """Match VOCA's two-frame validation loss, averaging all eight styles."""
    with tf.Graph().as_default() as graph, tf.Session(graph=graph) as session:
        saver = tf.train.import_meta_graph(checkpoint + '.meta', clear_devices=True)
        saver.restore(session, checkpoint)
        tensor = graph.get_tensor_by_name
        pred = tensor('VOCA/output_decoder:0')
        real = tensor('VOCA/Target/target_vertices:0')
        pos = reconstruction_loss(pred, real, want_absolute_loss=False)
        vel = reconstruction_loss(pred[1::2] - pred[::2], real[1::2] - real[::2],
                                  want_absolute_loss=False)
        # Each pair ends in one distinct frame. Do not count the previous frame twice for RMSE.
        mse = reconstruction_loss(pred[1::2], real[1::2], want_absolute_loss=False)
        totals = np.zeros(3, dtype=np.float64)
        styles = data.get_num_training_subjects()
        batch_size = cfg['batch_size']
        for start in range(0, len(indices), batch_size):
            ids = indices[start:start + batch_size]
            audio, vertices, templates, _ = data.slice_data(ids)

            def repeat_styles(batch):
                return np.tile(batch.astype(np.float32, copy=False), (styles, 1, 1))[..., None]

            feed = {
                tensor('VOCA/Inputs_encoder/speech_features:0'): repeat_styles(audio),
                tensor('VOCA/Inputs_encoder/condition_subject_id:0'): np.repeat(
                    np.arange(styles, dtype=np.int32), len(audio)),
                tensor('VOCA/Inputs_encoder/is_training:0'): False,
                tensor('VOCA/Inputs_decoder/template_placeholder:0'): repeat_styles(templates),
                real: repeat_styles(vertices),
            }
            totals += len(ids) * np.asarray(session.run([pos, vel, mse], feed), dtype=np.float64)
        if not np.isfinite(totals).all():
            raise ValueError('Non-finite evaluation metrics')
        position, velocity, mean_squared_distance = totals / len(indices)
        loss = position + cfg['velocity_weight'] * velocity
        print('{} | loss {:.8g} | position {:.8g} | velocity (unweighted) {:.8g} | '
              'vertex RMSE {:.5f} mm'.format(checkpoint, loss, position, velocity,
                                             1000 * np.sqrt(mean_squared_distance)), flush=True)
        return loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('training'))
    parser.add_argument('--split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--model', choices=['latest', 'candidate', 'compare'], default='latest')
    args = parser.parse_args()
    if args.split == 'test' and args.model == 'compare':
        parser.error('Compare models on validation data, then test one selected checkpoint.')
    cfg = read_config(str(args.run / 'config.pkl'))
    if not cfg:
        parser.error('Missing saved training configuration')
    if (cfg['num_consecutive_frames'] != 2 or cfg['absolute_reconstruction_loss']
            or cfg['verts_regularizer_weight'] or cfg['acceleration_weight']):
        parser.error('Expected the two-frame squared position and velocity loss configuration')
    folders = {'latest': 'checkpoints', 'candidate': 'best_validation'}
    names = list(folders) if args.model == 'compare' else [args.model]
    checkpoints = {key: tf.train.latest_checkpoint(str(args.run / folders[key])) for key in names}
    if not all(checkpoints.values()):
        parser.error('Missing requested checkpoint: {}'.format(checkpoints))
    data = DataHandler(cfg)
    indices = sorted(data.validation_indices if args.split == 'validation' else data.testing_indices)
    if not indices:
        parser.error('Empty held-out split')
    print('{}: {} frames, {} styles'.format(args.split, len(indices), data.get_num_training_subjects()))
    losses = {name: score(data, indices, cfg, path) for name, path in checkpoints.items()}
    if args.model == 'compare':
        print('Lower validation loss:', min(losses, key=losses.get))


if __name__ == '__main__':
    main()
