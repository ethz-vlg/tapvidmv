"""Blender 4.2+ worker for export_comparison_videos.py (not a Python entry point)."""
from pathlib import Path
import argparse
import json
import math
import sys
import time
import bpy
import numpy as np
from mathutils import Vector

def linear(c):
 c=np.asarray(c,dtype=np.float32)/255.
 return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)

def material(name,color=None,attribute=False):
 mat=bpy.data.materials.new(name);mat.use_nodes=True
 nodes=mat.node_tree.nodes;nodes.clear();out=nodes.new('ShaderNodeOutputMaterial');em=nodes.new('ShaderNodeEmission')
 if attribute:
  at=nodes.new('ShaderNodeAttribute');at.attribute_name='rgb';mat.node_tree.links.new(at.outputs['Color'],em.inputs['Color'])
 else:em.inputs['Color'].default_value=(*linear(color),1)
 mat.node_tree.links.new(em.outputs[0],out.inputs['Surface']);return mat

def cloud(name,points,colors,radius=.0075):
 good=np.isfinite(points).all(axis=1);points=points[good];colors=colors[good]
 mesh=bpy.data.meshes.new(name);mesh.vertices.add(len(points));mesh.vertices.foreach_set('co',points.astype(np.float32).ravel());mesh.update()
 attr=mesh.color_attributes.new(name='rgb',type='FLOAT_COLOR',domain='POINT')
 rgba=np.ones((len(points),4),np.float32);rgba[:,:3]=linear(colors);attr.data.foreach_set('color',rgba.ravel())
 obj=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(obj)
 group=bpy.data.node_groups.new(name+' nodes','GeometryNodeTree')
 group.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry')
 group.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry')
 i=group.nodes.new('NodeGroupInput');o=group.nodes.new('NodeGroupOutput');p=group.nodes.new('GeometryNodeMeshToPoints');p.mode='VERTICES';p.inputs['Radius'].default_value=radius
 m=group.nodes.new('GeometryNodeSetMaterial');m.inputs['Material'].default_value=material(name+' rgb',attribute=True)
 group.links.new(i.outputs['Geometry'],p.inputs['Mesh']);group.links.new(p.outputs['Points'],m.inputs['Geometry']);group.links.new(m.outputs['Geometry'],o.inputs['Geometry'])
 obj.modifiers.new(name='Exact input points',type='NODES').node_group=group
 return obj

def line(name,points,color,radius):
 points=np.asarray(points)
 if len(points)<2 or not np.isfinite(points).all():return
 curve=bpy.data.curves.new(name,'CURVE');curve.dimensions='3D';curve.resolution_u=1;curve.bevel_depth=radius;curve.bevel_resolution=2
 sp=curve.splines.new('POLY');sp.points.add(len(points)-1)
 for p,co in zip(sp.points,points):p.co=(*co,1)
 obj=bpy.data.objects.new(name,curve);bpy.context.collection.objects.link(obj);obj.data.materials.append(material(name,color));return obj

def sphere(name,point,color,radius):
 if not np.isfinite(point).all():return
 bpy.ops.mesh.primitive_uv_sphere_add(segments=12,ring_count=6,radius=radius,location=point)
 obj=bpy.context.object;obj.name=name;obj.data.materials.append(material(name,color));return obj

def setup(width,height,samples):
 bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
 for groups in [bpy.data.meshes,bpy.data.curves,bpy.data.materials,bpy.data.node_groups]:
  for x in list(groups):
   if x.users==0:groups.remove(x)
 scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.samples=samples;scene.cycles.use_denoising=False
 scene.cycles.max_bounces=1;scene.cycles.diffuse_bounces=0;scene.cycles.glossy_bounces=0;scene.cycles.transmission_bounces=0
 scene.cycles.device='CPU'
 scene.render.resolution_x=width;scene.render.resolution_y=height;scene.render.resolution_percentage=100
 scene.render.image_settings.file_format='PNG';scene.render.image_settings.color_mode='RGB';scene.render.film_transparent=False
 scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs[0].default_value=(*linear([246,248,251]),1)
 scene.view_settings.view_transform='Standard';scene.view_settings.look='Medium High Contrast' if False else 'None';scene.view_settings.exposure=0;scene.view_settings.gamma=1
 scene.render.threads_mode='FIXED'
 return scene


def segments(name, lines, color, radius):
    lines = [np.asarray(x) for x in lines if len(x) >= 2 and np.isfinite(x).all()]
    if not lines:
        return
    curve = bpy.data.curves.new(name, 'CURVE')
    curve.dimensions = '3D'
    curve.bevel_depth = radius
    curve.bevel_resolution = 2
    for strip in lines:
        sp = curve.splines.new('POLY')
        sp.points.add(len(strip) - 1)
        for p, xyz in zip(sp.points, strip):
            p.co = (*xyz, 1)
    ob = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(ob)
    ob.data.materials.append(material(name, color))


def ring(point, color, radius, minor):
    bpy.ops.mesh.primitive_torus_add(major_segments=24, minor_segments=6, location=point,
                                   major_radius=radius, minor_radius=minor)
    ob = bpy.context.object
    ob.data.materials.append(material('GT target ring', color))
    return ob


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--method', required=True)
    p.add_argument('--variant', choices=['orbit', 'side_history', 'context', 'follow'], required=True)
    p.add_argument('--frames', required=True)
    p.add_argument('--device', default='CPU')
    a = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
    description = json.loads((a.output / 'scene.json').read_text())
    cfg = description['render_config']
    method = next(m for m in description['methods'] if m['id'] == a.method)
    gt = np.asarray(description['methods'][0]['tracks'])
    pred = np.asarray(method['tracks'])
    valid = np.asarray(method['valid'])
    visible = np.asarray(description['gt_visible'])
    colors = description['track_colors']
    target = np.asarray(description['target'])
    follow = description['follow_track_index']
    up = np.asarray(description['up'])
    horizontal = np.array([1., 0., 0.])
    if abs(horizontal @ up) > .99:
        horizontal = np.array([0., 1., 0.])
    horizontal -= (horizontal @ up) * up
    horizontal /= np.linalg.norm(horizontal)
    lateral = np.cross(up, horizontal)
    orientation = np.stack([horizontal, lateral, up], axis=1)
    # Smooth only the presentation camera; numerical tracks remain untouched.
    follow_track = gt[:, follow].copy()
    follow_valid = np.asarray(description['methods'][0]['valid'])[:, follow]
    for k in range(3):
        follow_track[:, k] = np.interp(np.arange(len(gt)), np.flatnonzero(follow_valid), follow_track[follow_valid, k])
    kernel = np.exp(-.5 * (np.arange(-5, 6) / 2.) ** 2)
    kernel /= kernel.sum()
    follow_path = np.stack([np.convolve(np.pad(follow_track[:, k], (5, 5), mode='edge'), kernel, mode='valid') for k in range(3)], axis=1)
    output = a.output / 'renders' / a.variant / a.method
    output.mkdir(parents=True, exist_ok=True)
    if a.device != 'CPU':
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = a.device
        prefs.get_devices()
        enabled = [d for d in prefs.devices if d.type == a.device]
        if not enabled:
            raise RuntimeError(f'No Blender {a.device} device available')
        for d in prefs.devices:
            d.use = d in enabled
    frames = [int(t) for t in a.frames.split(',')]
    receipt = {'renderer': 'Blender ' + bpy.app.version_string + ' Cycles', 'device': a.device,
               'fingerprint': description['fingerprint'], 'method': a.method, 'variant': a.variant,
               'color': 'Input RGB; emission material; Standard display transform; no relighting or denoising',
               'frames': []}
    receipt_path = output / f'receipt_{frames[0]:04d}_{frames[-1]:04d}.json'
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        if previous.get('fingerprint') == description['fingerprint']:
            receipt['frames'] = previous['frames']
    start = time.monotonic()
    for t in frames:
        source_index = description['frame_indices'].index(t)
        indices = [source_index * cfg['subframes'] + sub for sub in range(cfg['subframes'])]
        if all((output / f'{i:04d}.png').exists() for i in indices):
            continue
        with np.load(a.output / 'payloads' / a.method / f'frame_{t:04d}.npz') as data:
            scene = setup(*cfg['cell_size'], cfg['samples'])
            if a.device != 'CPU':
                scene.cycles.device = 'GPU'
            mask = data['human_roi'] if a.variant in ['orbit', 'side_history'] else np.ones(len(data['points']), bool)
            cloud('Actual reconstructed geometry', data['points'][mask], data['colors_rgb'][mask], cfg['point_radius'])
            # Grid is optional and only represents a user-specified floor plane.
            if description.get('floor_z') is not None:
                origin = up * description['floor_z']
                strips = []
                for n in np.arange(-4, 4.01, .5) * cfg['camera_scale']:
                    extent = 4 * cfg['camera_scale']
                    strips += [[origin + horizontal * n - lateral * extent, origin + horizontal * n + lateral * extent],
                               [origin + lateral * n - horizontal * extent, origin + lateral * n + horizontal * extent]]
                segments('GT world reference grid', strips, [180, 191, 207], .001)
            rings, errors, history = [], [], []
            ids = [follow] if a.variant == 'follow' else range(len(description['track_ids']))
            for j in ids:
                if not visible[t, j] or not valid[t, j]:
                    continue
                ring_scale = cfg['track_radius'] / .04
                rings += [ring(gt[t, j], [35, 49, 69], cfg['track_radius'] * 1.25, .0045 * ring_scale),
                          ring(gt[t, j], [255, 255, 255], cfg['track_radius'] * 1.125, .005 * ring_scale)]
                sphere('Predicted track ' + str(description['track_ids'][j]), pred[t, j], colors[j], cfg['track_radius'])
                if a.method != 'gt':
                    errors.append([gt[t, j], pred[t, j]])
                trails = []
                for k in range(max(0, t - cfg['trail_frames']), t):
                    if visible[k:k + 2, j].all() and valid[k:k + 2, j].all():
                        trails.append(pred[k:k + 2, j])
                    if a.variant in ['side_history', 'follow'] and a.method != 'gt' and visible[k, j] and valid[k, j]:
                        history.append([gt[k, j], pred[k, j]])
                segments('Prediction trail ' + str(j), trails, colors[j], cfg['trail_radius'])
            segments('Past-frame errors', history, [255, 35, 65], cfg['history_error_radius'])
            segments('Current 3D error', errors, [255, 0, 35], cfg['error_radius'])
            camera = bpy.data.objects.new('Shared presentation camera', bpy.data.cameras.new('Presentation'))
            bpy.context.collection.objects.link(camera)
            scene.camera = camera
            camera.data.type = 'PERSP'
            camera.data.sensor_fit = 'VERTICAL'
            camera.data.sensor_height = 24
            camera.data.lens = 12 / math.tan(math.radians(18))
            camera.data.clip_start = min(.1, .01 * cfg['camera_scale'])
            camera.data.clip_end = max(200, 100 * cfg['camera_scale'])
            for sub, i in enumerate(indices):
                phase = i / max(len(description['frame_indices']) * cfg['subframes'] - 1, 1)
                aim = target.copy()
                if a.variant == 'orbit':
                    az, el, distance = -110 + 220 * phase, 18 + 9 * math.sin(math.pi * phase), 4.65
                elif a.variant == 'side_history':
                    az, el, distance = 6, 18, 4.35
                elif a.variant == 'context':
                    az, el, distance = -84 + 15 * math.sin(2 * math.pi * phase), 23, 5.1
                else:
                    az, el, distance = -70 + 25 * math.sin(math.pi * phase), 18, 2.35
                    alpha = sub / cfg['subframes']
                    aim = (1 - alpha) * follow_path[t] + alpha * follow_path[min(len(gt) - 1, t + 1)]
                az, el = math.radians(az), math.radians(el)
                offset = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
                camera.location = aim + distance * cfg['camera_scale'] * (orientation @ offset)
                # Explicit up vector supports datasets whose world is not Z-up.
                forward = Vector(aim) - camera.location
                z = -forward.normalized()
                x = Vector(up).cross(z).normalized()
                y = z.cross(x)
                from mathutils import Matrix
                camera.rotation_euler = Matrix((x, y, z)).transposed().to_euler()
                for ob in rings:
                    ob.rotation_euler = (camera.location - ob.location).to_track_quat('Z', 'Y').to_euler()
                path = output / f'{i:04d}.png'
                if not path.exists():
                    temp = path.with_suffix('.partial.png')
                    scene.render.filepath = str(temp)
                    bpy.ops.render.render(write_still=True)
                    temp.replace(path)
                receipt['frames'].append({'video_frame': i, 'dataset_frame': t, 'eye_m': list(camera.location), 'target_m': aim.tolist(), 'points': int(mask.sum())})
            print('COMPARISON_FRAME', a.method, a.variant, t, flush=True)
    receipt['seconds'] = time.monotonic() - start
    receipt['frames'] = list({f['video_frame']: f for f in receipt['frames']}.values())
    temp = receipt_path.with_suffix('.partial.json')
    temp.write_text(json.dumps(receipt, indent=2))
    temp.replace(receipt_path)


if __name__ == '__main__':
    main()
