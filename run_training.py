'''
Max-Planck-Gesellschaft zur Foerderung der Wissenschaften e.V. (MPG) is holder of all proprietary rights on this
computer program.

You can only use this computer program if you have closed a license agreement with MPG or you get the right to use
the computer program from someone who is authorized to grant you that right.

Any use of the computer program without a valid license is prohibited and liable to prosecution.

Copyright 2019 Max-Planck-Gesellschaft zur Foerderung der Wissenschaften e.V. (MPG). acting on behalf of its
Max Planck Institute for Intelligent Systems and the Max Planck Institute for Biological Cybernetics.
All rights reserved.

More information about VOCA is available at http://voca.is.tue.mpg.de.
For comments or questions, please email us at voca@tue.mpg.de
'''

import argparse
import os
import random
import shutil
import configparser
import tempfile
import numpy as np
from utils.tf_compat import tf

from config_parser import read_config, create_default_config
from utils.data_handler import DataHandler
from utils.batcher import Batcher
from utils.voca_model import VOCAModel as Model


def check_training(config, batcher):
    """Exercise a real batch without touching the production checkpoints."""
    random.seed(42)
    np.random.seed(42)
    tf.set_random_seed(42)
    with tempfile.TemporaryDirectory(prefix='voca-check-') as tmp, tf.Session() as session:
        config = dict(config, checkpoint_dir=tmp, num_render_sequences=0)
        model = Model(session=session, config=config, batcher=batcher)
        model.build_graph()
        try:
            stats = [v for v in tf.global_variables() if '/batch_norm/moving_' in v.name]
            before, initial_stats = session.run([model.t_vars, stats])
            trace = tf.RunMetadata()
            loss, _, _, _ = model._training_step(run_metadata=trace)
            devices = {dev.device for dev in trace.step_stats.dev_stats
                       if any('conv2d' in node.node_name.lower() for node in dev.node_stats)}
            print('VOCA convolution devices:', sorted(devices))
            if not devices:
                raise RuntimeError('No convolution trace was recorded. Check TensorFlow profiling support.')
            if any(d.device_type == 'GPU' for d in session.list_devices()) and not any(
                    'GPU:' in device.upper() for device in devices):
                raise RuntimeError('No VOCA convolution found on a visible GPU')
            updated_stats = session.run(stats)
            if not stats or all(np.array_equal(a, b) for a, b in zip(initial_stats, updated_stats)):
                raise RuntimeError('Batch normalization did not update its moving statistics')
            step, trained = session.run([model.global_step, model.t_vars])
            val_loss, _ = model._validation_step()
            for a, b in zip(updated_stats, session.run(stats)):
                np.testing.assert_array_equal(a, b, err_msg='Validation changed batch normalization')
            if step != 1 or all(np.array_equal(a, b) for a, b in zip(before, trained)):
                raise RuntimeError('The training step did not update the model')
            if not np.isfinite([loss, val_loss]).all() or not all(np.isfinite(a).all() for a in trained):
                raise ValueError('Non-finite loss or weights')
            print('Step {} | train {:.8g} | validation {:.8g}'.format(step, loss, val_loss))
            model._save(step)
            checkpoint = tf.train.latest_checkpoint(model.save_path)
            # Match inference: reload the .meta file in a fresh graph.
            with tf.Graph().as_default() as graph, tf.Session(graph=graph) as restored:
                saver = tf.train.import_meta_graph(checkpoint + '.meta')
                saver.restore(restored, checkpoint)
                graph.get_tensor_by_name('VOCA/output_decoder:0')
                tensors = [graph.get_tensor_by_name(var.name) for var in model.t_vars]
                for actual, expected in zip(restored.run(tensors), trained):
                    np.testing.assert_array_equal(actual, expected)
                if restored.run(graph.get_tensor_by_name(model.global_step.name)) != step:
                    raise RuntimeError('Failed to restore global step')
            print('PASS: real training batch, validation, checkpoint save and restore')
        finally:
            model.train_writer.close()
            model.validation_writer.close()


def main():
    parser = argparse.ArgumentParser()
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument('--prepare-data', action='store_true',
                        help='Cache DeepSpeech features and report matched frame counts')
    checks.add_argument('--smoke-test', action='store_true',
                        help='Check one training and validation batch with a temporary checkpoint')
    checks.add_argument('--resume', action='store_true',
                        help='Resume the existing training directory from its last saved epoch')
    parser.add_argument('--cache-vertices', action='store_true',
                        help='Read the vertex array into RAM once (6.93 GiB for VOCASET)')
    parser.add_argument('--seed', type=int, help='Initial random seed for training')
    args = parser.parse_args()

    pkg_path, _ = os.path.split(os.path.realpath(__file__))
    init_config_fname = os.path.join(pkg_path, 'training_config.cfg')
    if not os.path.exists(init_config_fname):
        print('Config not found %s' % init_config_fname)
        create_default_config(init_config_fname)

    config = configparser.ConfigParser()
    config.read(init_config_fname)

    if not config.get('Input Output', 'processed_audio_path'):
        config.set('Input Output', 'processed_audio_path', './training_data/processed_audio_%s.pkl' % config.get('Audio Parameters', 'audio_feature_type'))

    if args.prepare_data or args.smoke_test:
        settings = read_config(init_config_fname)
        settings['processed_audio_path'] = config.get('Input Output', 'processed_audio_path')
        data = DataHandler(settings)
        print('Frames: train {} | validation {} | test {}'.format(*map(len, data.get_data_splits())))
        if args.smoke_test:
            check_training(settings, Batcher(data))
        return

    checkpoint_dir = config.get('Input Output', 'checkpoint_dir')
    if args.resume:
        if not os.path.isfile(os.path.join(checkpoint_dir, 'config.pkl')):
            parser.error('No saved training config in ' + checkpoint_dir)
        if not tf.train.latest_checkpoint(os.path.join(checkpoint_dir, 'checkpoints')):
            parser.error('No saved checkpoint in ' + checkpoint_dir)
    elif os.path.exists(checkpoint_dir):
        print('Checkpoint dir already exists %s' % checkpoint_dir)
        key = input('Press "q" to quit, "x" to erase existing folder, and any other key to continue training: ')
        if key.lower() == 'q':
            return
        elif key.lower() == 'x':
            try:
                shutil.rmtree(checkpoint_dir, ignore_errors=True)
            except:
                print('Failed deleting checkpoint directory')

    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)

    config_fname = os.path.join(checkpoint_dir, 'config.pkl')
    if os.path.exists(config_fname):
        print('Use existing config %s' % config_fname)
    else:
        with open(config_fname, 'w') as fp:
            config.write(fp)
            fp.close()

    config = read_config(config_fname)
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        tf.set_random_seed(args.seed)
    data_handler = DataHandler(config)
    if args.cache_vertices:
        data_handler.cache_vertices()
    batcher = Batcher(data_handler)

    with tf.Session() as session:
        model = Model(session=session, config=config, batcher=batcher)
        model.build_graph()
        try:
            model.load()
            model.train()
        finally:
            model.train_writer.close()
            model.validation_writer.close()

if __name__ == '__main__':
    main()
