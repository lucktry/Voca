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


import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from utils.tf_compat import tf
from subprocess import call
from scipy.io import wavfile

from utils.audio_handler import AudioHandler


def load_template(filename):
    """Read the bundled binary FLAME format without the optional mesh package."""
    if Path(filename).suffix.lower() == '.ply':
        with open(filename, 'rb') as stream:
            header = [stream.readline(256).strip() for _ in range(9)]
            if header == [b'ply', b'format binary_little_endian 1.0', b'element vertex 5023',
                          b'property float x', b'property float y', b'property float z',
                          b'element face 9976', b'property list uchar int vertex_indices',
                          b'end_header']:
                vertices = np.fromfile(stream, '<f4', count=5023 * 3).reshape(5023, 3)
                faces = np.fromfile(stream, [('count', 'u1'), ('ids', '<i4', (3,))], count=9976)
                if len(faces) != 9976 or not np.all(faces['count'] == 3):
                    raise ValueError('Incomplete or non-triangular FLAME mesh')
                indices = faces['ids'].copy()
                if indices.min() < 0 or indices.max() >= len(vertices) or not np.isfinite(vertices).all():
                    raise ValueError('Invalid FLAME coordinates or face indices')
                return SimpleNamespace(v=vertices, f=indices)
    # Keep support for other template formats with the original dependencies.
    from psbody.mesh import Mesh
    return Mesh(filename=filename)

def process_audio(ds_path, audio, sample_rate):
    config = {}
    config['deepspeech_graph_fname'] = ds_path
    config['audio_feature_type'] = 'deepspeech'
    config['num_audio_features'] = 29

    config['audio_window_size'] = 16
    config['audio_window_stride'] = 1

    tmp_audio = {'subj': {'seq': {'audio': audio, 'sample_rate': sample_rate}}}
    audio_handler = AudioHandler(config)
    return audio_handler.process(tmp_audio)['subj']['seq']['audio']


def output_sequence_meshes(sequence_vertices, template, out_path, uv_template_fname='', texture_img_fname=''):
    mesh_out_path = os.path.join(out_path, 'meshes')
    if not os.path.exists(mesh_out_path):
        os.makedirs(mesh_out_path)

    if not uv_template_fname and not texture_img_fname:
        # Wavefront uses 1-based vertex indices. Topology is constant over time.
        faces = ''.join('f %d %d %d\n' % tuple(face) for face in template.f + 1)
        fmt = 'v %.9g %.9g %.9g\n' * len(template.v)
        for frame, vertices in enumerate(sequence_vertices):
            path = os.path.join(mesh_out_path, '%05d.obj' % frame)
            with open(path, 'w', encoding='ascii') as obj:
                obj.write(fmt % tuple(vertices.ravel()))
                obj.write(faces)
        return

    from psbody.mesh import Mesh
    if os.path.exists(uv_template_fname):
        uv_template = Mesh(filename=uv_template_fname)
        vt, ft = uv_template.vt, uv_template.ft
    else:
        vt, ft = None, None

    num_frames = sequence_vertices.shape[0]
    for i_frame in range(num_frames):
        out_fname = os.path.join(mesh_out_path, '%05d.obj' % i_frame)
        out_mesh = Mesh(sequence_vertices[i_frame], template.f)
        if vt is not None and ft is not None:
            out_mesh.vt, out_mesh.ft = vt, ft
        if os.path.exists(texture_img_fname):
            out_mesh.set_texture_image(texture_img_fname)
        out_mesh.write_obj(out_fname)

def render_sequence_meshes(audio_fname, sequence_vertices, template, out_path, uv_template_fname='', texture_img_fname=''):
    if not uv_template_fname and not texture_img_fname:
        from utils.mesh_preview import render_video
        return render_video(audio_fname, sequence_vertices, template.f, out_path)

    import cv2
    from psbody.mesh import Mesh
    from utils.rendering import render_mesh_helper

    if not os.path.exists(out_path):
        os.makedirs(out_path)

    tmp_video_file = tempfile.NamedTemporaryFile('w', suffix='.mp4', dir=out_path)
    if int(cv2.__version__[0]) < 3:
        writer = cv2.VideoWriter(tmp_video_file.name, cv2.cv.CV_FOURCC(*'mp4v'), 60, (800, 800), True)
    else:
        writer = cv2.VideoWriter(tmp_video_file.name, cv2.VideoWriter_fourcc(*'mp4v'), 60, (800, 800), True)

    if os.path.exists(uv_template_fname) and os.path.exists(texture_img_fname):
        uv_template = Mesh(filename=uv_template_fname)
        vt, ft = uv_template.vt, uv_template.ft
        tex_img = cv2.imread(texture_img_fname)[:,:,::-1]
    else:
        vt, ft = None, None
        tex_img = None

    num_frames = sequence_vertices.shape[0]
    center = np.mean(sequence_vertices[0], axis=0)
    for i_frame in range(num_frames):
        render_mesh = Mesh(sequence_vertices[i_frame], template.f)
        if vt is not None and ft is not None:
            render_mesh.vt, render_mesh.ft = vt, ft
        img = render_mesh_helper(render_mesh, center, tex_img=tex_img)
        writer.write(img)
    writer.release()

    video_fname = os.path.join(out_path, 'video.mp4')
    cmd = ('ffmpeg' + ' -i {0} -i {1} -vcodec h264 -ac 2 -channel_layout stereo -pix_fmt yuv420p {2}'.format(
        audio_fname, tmp_video_file.name, video_fname)).split()
    call(cmd)


def inference(tf_model_fname, ds_fname, audio_fname, template_fname, condition_idx, out_path, render_sequence=True, uv_template_fname='', texture_img_fname=''):
    template = load_template(template_fname)
    if not 1 <= condition_idx <= 8:
        raise ValueError('Expected a style in the range 1 to 8')
    if not Path(tf_model_fname + '.meta').is_file():
        raise FileNotFoundError('Missing VOCA checkpoint: ' + tf_model_fname)

    sample_rate, audio = wavfile.read(audio_fname)
    if audio.ndim != 1:
        print('Audio has multiple channels, only first channel is considered')
        audio = audio[:,0]

    # AudioHandler expects samples on the signed 16-bit scale before resampling.
    if np.issubdtype(audio.dtype, np.floating):
        audio = np.clip(audio, -1, 1) * 32767
    elif audio.dtype == np.uint8:
        audio = (audio.astype(np.float32) - 128) * 256
    elif audio.dtype == np.int32:
        audio = audio >> 16
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Expected a non-empty, finite WAV signal')
    features = process_audio(ds_fname, audio, sample_rate)
    num_frames = len(features)
    if not num_frames or not np.isfinite(features).all():
        raise ValueError('No usable DeepSpeech features')
    print('DeepSpeech windows:', features.shape, 'VOCA:', tf_model_fname, 'style:', condition_idx)
    with tf.Graph().as_default() as graph, tf.Session(graph=graph) as session:
        saver = tf.train.import_meta_graph(tf_model_fname + '.meta', clear_devices=True)
        saver.restore(session, tf_model_fname)
        tensor = graph.get_tensor_by_name
        feed_dict = {
            tensor('VOCA/Inputs_encoder/speech_features:0'): features[..., None],
            tensor('VOCA/Inputs_encoder/condition_subject_id:0'): np.full(num_frames, condition_idx - 1, np.int32),
            tensor('VOCA/Inputs_encoder/is_training:0'): False,
            tensor('VOCA/Inputs_decoder/template_placeholder:0'): np.repeat(
                template.v[None, ..., None], num_frames, axis=0),
        }
        predicted_vertices = session.run(tensor('VOCA/output_decoder:0'), feed_dict)[..., 0]
    if predicted_vertices.shape != (num_frames, len(template.v), 3) or not np.isfinite(predicted_vertices).all():
        raise ValueError('Invalid VOCA mesh predictions')
    output = Path(out_path)
    output.mkdir(parents=True, exist_ok=True)
    if any(p.stem.isdigit() and int(p.stem) >= num_frames for p in (output / 'meshes').glob('*.obj')):
        raise FileExistsError('Longer sequence already exists here. Choose a fresh --out_path.')
    np.save(output / 'vertices.npy', predicted_vertices)
    np.save(output / 'faces.npy', template.f)
    print('VOCA vertices:', predicted_vertices.shape, 'triangles:', len(template.f))
    output_sequence_meshes(predicted_vertices, template, out_path, uv_template_fname, texture_img_fname)
    print('Wrote', num_frames, 'OBJ files to', output / 'meshes')
    if render_sequence:
        render_sequence_meshes(audio_fname, predicted_vertices, template, out_path, uv_template_fname, texture_img_fname)


def inference_interpolate_styles(tf_model_fname, ds_fname, audio_fname, template_fname, condition_weights, out_path):
    template = load_template(template_fname)

    sample_rate, audio = wavfile.read(audio_fname)
    if audio.ndim != 1:
        print('Audio has multiple channels, only first channel is considered')
        audio = audio[:, 0]

    processed_audio = process_audio(ds_fname, audio, sample_rate)

    # Load previously saved meta graph in the default graph
    saver = tf.train.import_meta_graph(tf_model_fname + '.meta')
    graph = tf.get_default_graph()

    speech_features = graph.get_tensor_by_name(u'VOCA/Inputs_encoder/speech_features:0')
    condition_subject_id = graph.get_tensor_by_name(u'VOCA/Inputs_encoder/condition_subject_id:0')
    is_training = graph.get_tensor_by_name(u'VOCA/Inputs_encoder/is_training:0')
    input_template = graph.get_tensor_by_name(u'VOCA/Inputs_decoder/template_placeholder:0')
    output_decoder = graph.get_tensor_by_name(u'VOCA/output_decoder:0')

    non_zeros = np.where(condition_weights > 0.0)[0]
    condition_weights[non_zeros] /= sum(condition_weights[non_zeros])

    num_frames = processed_audio.shape[0]
    output_vertices = np.zeros((num_frames, template.v.shape[0], template.v.shape[1]))

    with tf.Session() as session:
        # Restore trained model
        saver.restore(session, tf_model_fname)

        for condition_id in non_zeros:
            feed_dict = {speech_features: np.expand_dims(np.stack(processed_audio), -1),
                         condition_subject_id: np.repeat(condition_id, num_frames),
                         is_training: False,
                         input_template: np.repeat(template.v[np.newaxis, :, :, np.newaxis], num_frames, axis=0)}
            predicted_vertices = np.squeeze(session.run(output_decoder, feed_dict))
            output_vertices += condition_weights[condition_id] * predicted_vertices

        output_sequence_meshes(output_vertices, template, out_path)
