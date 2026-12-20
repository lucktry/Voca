"""Render untextured VOCA meshes without a display, OpenGL or an extra Python package."""

import argparse
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from numba import njit
from scipy.spatial import cKDTree


@njit
def _visibility(vertices, normals, areas, pairs):
    """Approximate local ambient occlusion by treating each vertex as a small disk."""
    shadow = np.zeros(len(vertices))
    for i, j in pairs:
        x = vertices[j, 0] - vertices[i, 0]
        y = vertices[j, 1] - vertices[i, 1]
        z = vertices[j, 2] - vertices[i, 2]
        a = normals[i, 0]*x + normals[i, 1]*y + normals[i, 2]*z
        b = -(normals[j, 0]*x + normals[j, 1]*y + normals[j, 2]*z)
        if a <= 0 or b <= 0:
            continue
        d2 = x*x + y*y + z*z + 1e-10
        factor = a * b / d2 * max(0., 1. - d2 / .035**2)
        shadow[i] += factor * areas[j] / (math.pi*d2 + areas[j])
        shadow[j] += factor * areas[i] / (math.pi*d2 + areas[i])
    return np.exp(-1.9 * shadow)


def _shade(vertices, faces, pairs):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    normal = np.zeros_like(vertices)
    area = np.zeros(len(vertices))
    weights = np.linalg.norm(cross, axis=1) / 6
    for column in faces.T:
        np.add.at(normal, column, cross)
        np.add.at(area, column, weights)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    ao = _visibility(vertices, normal, area, pairs)
    nx, ny, nz = normal.T
    key = np.clip(-.51*nx + .59*ny + .63*nz + .15, 0, 1.15) / 1.15
    fill = np.maximum(.8*nx + .12*ny + .58*nz, 0)
    rim = np.maximum(.85*nx + .42*ny - .32*nz, 0)**2
    gloss = np.maximum(-.282*nx + .327*ny + .902*nz, 0)**28
    # Warm clay, cool skylight and a narrow rim separating the head from the backdrop.
    rgb = ((.095 + .055*ny)[:, None] * [0.73, 0.84, 1.0]
           + key[:, None] * [.78, .68, .55] + fill[:, None] * [.13, .17, .21]
           + rim[:, None] * [.34, .57, .77] + gloss[:, None] * .075)
    rgb *= ao[:, None]
    return 255 * np.sqrt(np.clip(rgb, 0, 1))


@njit
def _rasterize(points, faces, colors, background):
    """Z-buffer with smooth shading, followed by 2x2 supersampling."""
    image = background.copy()
    size = len(image)
    depth = np.full((size, size), -np.inf, np.float32)
    for a, b, c in faces:
        ax, ay, az = points[a]
        bx, by, bz = points[b]
        cx, cy, cz = points[c]
        det = (bx-ax)*(cy-ay) - (by-ay)*(cx-ax)
        if abs(det) < 1e-9:
            continue
        left = max(0, math.ceil(min(ax, bx, cx)))
        right = min(size, math.floor(max(ax, bx, cx)) + 1)
        top = max(0, math.ceil(min(ay, by, cy)))
        bottom = min(size, math.floor(max(ay, by, cy)) + 1)
        for y in range(top, bottom):
            for x in range(left, right):
                u = ((x-ax)*(cy-ay) - (y-ay)*(cx-ax)) / det
                v = ((y-ay)*(bx-ax) - (x-ax)*(by-ay)) / det
                w = 1 - u - v
                if min(u, v, w) < -1e-8:
                    continue
                z = w*az + u*bz + v*cz
                if z > depth[y, x]:
                    depth[y, x] = z
                    if det > 0:
                        # Seen through the open mouth, the inside of the head is unlit.
                        image[y, x, 0] = 27
                        image[y, x, 1] = 21
                        image[y, x, 2] = 23
                    else:
                        for k in range(3):
                            image[y, x, k] = w*colors[a, k] + u*colors[b, k] + v*colors[c, k]
    output = np.empty((size//2, size//2, 3), np.uint8)
    for i in range(0, size, 2):
        for j in range(0, size, 2):
            for k in range(3):
                output[i//2, j//2, k] = (image[i, j, k] + image[i+1, j, k] +
                                           image[i, j+1, k] + image[i+1, j+1, k] + 2) // 4
    return output


def render_frames(vertices, faces, size=960):
    """Use a fixed camera in front of the FLAME template. All coordinates are in metres."""
    if (vertices.ndim != 3 or vertices.shape[2] != 3 or not len(vertices)
            or not np.isfinite(vertices).all() or faces.ndim != 2 or faces.shape[1] != 3
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= vertices.shape[1]):
        raise ValueError('Invalid mesh sequence')
    pairs = cKDTree(vertices[0]).query_pairs(.056, output_type='ndarray').astype(np.int32)
    y, x = np.ogrid[-1:1:complex(2*size), -1:1:complex(2*size)]
    glow = np.exp(-1.6 * ((x - .18)**2 + (y + .22)**2))
    background = np.uint8([12, 19, 29] + glow[..., None] * [27, 43, 49])
    for frame in vertices:
        xyz = np.asarray(frame, dtype=np.float64)
        colors = _shade(xyz, faces, pairs)
        points = xyz.copy()
        points[:, 2] = 1 / (1 - xyz[:, 2])
        points[:, :2] = size - .5 + 2*size*3.43 * (xyz[:, :2] - [0, .011]) * [1, -1] * points[:, 2:]
        yield _rasterize(points, faces, colors, background)


def render_video(audio, vertices, faces, out_path):
    """Stream RGB frames to either Linux FFmpeg or Windows FFmpeg via WSL interop."""
    ffmpeg = shutil.which('ffmpeg') or shutil.which('ffmpeg.exe')
    if not ffmpeg:
        raise FileNotFoundError('Add ffmpeg or ffmpeg.exe to PATH')
    def filename(path):
        absolute = str(Path(path).resolve())
        if ffmpeg.endswith('.exe') and shutil.which('wslpath'):
            return subprocess.check_output(['wslpath', '-w', absolute], text=True).strip()
        return absolute

    output = Path(out_path)
    output.mkdir(parents=True, exist_ok=True)
    size = 960
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        video = Path(tmp) / 'video.mp4'
        cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-f', 'rawvideo',
               '-pixel_format', 'rgb24', '-video_size', f'{size}x{size}', '-framerate', '60',
               '-i', 'pipe:0', '-i', filename(audio), '-map', '0:v:0', '-map', '1:a:0',
               '-c:v', 'libx264', '-crf', '16', '-pix_fmt', 'yuv420p', '-c:a', 'aac',
               '-ar', '48000', '-b:a', '128k', '-movflags', '+faststart', filename(video)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i, image in enumerate(render_frames(vertices, faces, size), 1):
                encoder.stdin.write(image.tobytes())
                if i % 60 == 0 or i == len(vertices):
                    print(f'Rendered {i}/{len(vertices)} frames', flush=True)
            encoder.stdin.close()
            if encoder.wait():
                raise subprocess.CalledProcessError(encoder.returncode, cmd)
        video.replace(output / 'video.mp4')
    print('Saved', output / 'video.mp4')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Render saved VOCA predictions with the original audio')
    parser.add_argument('output', type=Path, help='Folder containing vertices.npy and faces.npy')
    parser.add_argument('audio', type=Path, help='Original WAV file')
    args = parser.parse_args()
    render_video(args.audio, np.load(args.output / 'vertices.npy', mmap_mode='r'),
                 np.load(args.output / 'faces.npy'), args.output)
