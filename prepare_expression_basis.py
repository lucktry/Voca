"""Build VOCA's expression initializer from the training split using NumPy.

Run from the repository root with trusted VOCA training data. Each column of
the saved array is a principal direction of the centered mesh displacements.
"""

import argparse
import configparser
import pickle
from itertools import product
from pathlib import Path

import numpy as np

from config_parser import set_default_paramters


def load_pickle(path):
    with open(path, 'rb') as stream:
        return pickle.load(stream, encoding='latin1')


def training_runs(config, n_frames, mesh_shape):
    """Group paired training frames into contiguous reads, one speaker per run."""
    paths = config['Input Output']
    split = config['Data Setup']
    audio_config = config['Audio Parameters']
    stride = audio_config.getint('audio_window_stride')
    window = audio_config.getint('audio_window_size')
    if stride < 1 or window < 1:
        raise ValueError('Audio window and stride must be positive')

    def pairs(group):
        return list(product(split['subject_for_' + group].split(),
                            split['sequence_for_' + group].split()))

    training = pairs('training')
    held_out = set(pairs('validation') + pairs('testing'))
    if set(training) & held_out or len(set(training)) != len(training):
        raise ValueError('Duplicate training pairs or overlap with validation/test')

    index = load_pickle(paths['data2array_verts_path'])
    audio = load_pickle(paths['raw_audio_path'])
    templates = load_pickle(paths['templates_path'])
    by_subject = {}
    skipped = 0
    for subject, sequence in training:
        if subject not in index or subject not in audio or subject not in templates:
            raise ValueError('Incomplete data for training speaker ' + subject)
        if sequence not in index[subject] or sequence not in audio[subject]:
            print('Skipping unpaired sequence:', subject, sequence)
            skipped += 1
            continue
        frames = index[subject][sequence]
        recording = audio[subject][sequence]
        # Match AudioHandler's 60 Hz resampling, padding and window stride,
        # then DataHandler's truncation to the shorter of the two streams.
        seconds = float(len(recording['audio'])) / recording['sample_rate']
        n_windows = len(range(0, round(60 * seconds) - window % 2, stride))
        count = min(len(frames), n_windows)
        if count < 1 or min(frames) != 0 or max(frames) != len(frames) - 1:
            raise ValueError('Empty or invalid frame range: ' + subject + '/' + sequence)
        by_subject.setdefault(subject, []).extend(frames[i] for i in range(count))

    seen = set()
    runs = []
    for subject, ids in by_subject.items():
        template = np.asarray(templates[subject], dtype=np.float64)
        if template.shape != mesh_shape or not np.isfinite(template).all():
            raise ValueError('Invalid template for ' + subject)
        ids = np.sort(np.asarray(ids, dtype=np.int64))
        if ids[0] < 0 or ids[-1] >= n_frames or seen.intersection(ids) or np.any(np.diff(ids) == 0):
            raise ValueError('Invalid or repeated vertex indices for ' + subject)
        seen.update(ids)
        for run in np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1):
            runs.append((int(run[0]), len(run), template.ravel()))
    print('Training: {} speakers, {}/{} sequences, {} paired frames'.format(
        len(by_subject), len(training) - skipped, len(training), len(seen)), flush=True)
    return sorted(runs, key=lambda run: run[0])


def displacement_blocks(vertices, runs, batch_size):
    # Use the .npy header for the byte offset and dtype. Bounded reads avoid
    # retaining pages from the full 14 GB memory map across successive passes.
    width = vertices.shape[1] * 3
    with open(vertices.filename, 'rb') as stream:
        for start, length, template in runs:
            stream.seek(vertices.offset + start * width * vertices.itemsize)
            for pos in range(0, length, batch_size):
                size = min(batch_size, length - pos) * width
                data = np.fromfile(stream, dtype=vertices.dtype, count=size)
                if data.size != size:
                    raise ValueError('Unexpected end of vertex array')
                block = data.reshape(-1, width).astype(np.float64, copy=False)
                block -= template
                yield block


def principal_directions(blocks, n_samples, width, components, seed):
    """Randomized subspace iteration on X.T @ X without forming the covariance."""
    if not 1 <= components <= min(width, n_samples - 1):
        raise ValueError('Too few training frames or coordinates for requested PCA rank')
    rank = min(components + 64, width, n_samples - 1)
    q = np.random.RandomState(seed).standard_normal((width, rank))
    mean = np.zeros(width)

    # Accumulate the mean alongside the first covariance product. Subsequent
    # passes operate on centered rows. QR keeps the power iterations stable.
    for step in range(3):
        print('Pass {}/4: fitting PCA subspace'.format(step + 1), flush=True)
        updated = np.zeros_like(q)
        for x in blocks():
            if step == 0:
                if not np.isfinite(x).all():
                    raise ValueError('Non-finite training vertices')
                mean += x.sum(axis=0)
            else:
                x -= mean
            updated += x.T @ (x @ q)
        if step == 0:
            mean /= n_samples
            updated -= n_samples * np.outer(mean, mean @ q)
        q, _ = np.linalg.qr(updated, mode='reduced')

    print('Pass 4/4: ordering principal directions', flush=True)
    gram = np.zeros((rank, rank))
    for x in blocks():
        x -= mean
        scores = x @ q
        gram += scores.T @ scores
    values, vectors = np.linalg.eigh(gram)
    if values[-components] <= np.finfo(float).eps * rank * values[-1]:
        raise ValueError('Training displacements have insufficient rank')
    basis = q @ vectors[:, -components:][:, ::-1]
    # Fix the otherwise arbitrary sign of each component.
    peaks = np.argmax(np.abs(basis), axis=0)
    basis *= np.sign(basis[peaks, np.arange(components)])
    return basis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='Default: training_config.cfg or built-in defaults')
    parser.add_argument('--output', type=Path, help='Write a separate .npy file for comparison')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=512, help='Frames per disk read')
    parser.add_argument('--force', action='store_true', help='Replace an existing expression basis')
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error('--batch-size must be positive')

    config = configparser.RawConfigParser()
    path = args.config or Path('training_config.cfg')
    if args.config or path.exists():
        with path.open() as stream:
            config.read_file(stream)
    else:
        set_default_paramters(config)
    paths = config['Input Output']
    model = config['Model Parameters']
    output = args.output or Path(paths['expression_basis_fname'])
    source = Path(paths['verts_mmaps_path'])
    if output.suffix != '.npy' or output.resolve() == source.resolve():
        parser.error('The basis must be a separate .npy file')
    if output.exists() and not args.force:
        parser.error('{} already exists. Use --force to replace it.'.format(output))

    vertices = np.load(str(source), mmap_mode='r', allow_pickle=False)
    mesh_shape = (model.getint('num_vertices'), 3)
    if vertices.ndim != 3 or vertices.shape[1:] != mesh_shape or not vertices.flags.c_contiguous:
        raise ValueError('Expected a C-contiguous array of shape (frames, {}, 3)'.format(mesh_shape[0]))
    runs = training_runs(config, vertices.shape[0], mesh_shape)
    n_samples = sum(length for _, length, _ in runs)
    components = min(model.getint('expression_dim'), 100)  # ExpressionLayer's limit

    def blocks():
        return displacement_blocks(vertices, runs, args.batch_size)

    basis = principal_directions(blocks, n_samples, mesh_shape[0] * 3, components, args.seed)
    if not np.allclose(basis.T @ basis, np.eye(components), atol=1e-8):
        raise ValueError('PCA basis failed orthonormality check')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb' if args.force else 'xb') as stream:
        np.save(stream, basis, allow_pickle=False)
    print('Saved {} with shape {}'.format(output, basis.shape))


if __name__ == '__main__':
    main()
