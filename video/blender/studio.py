"""Headless Blender renderer. Imported in the video interpreter only."""

from __future__ import annotations

from pathlib import Path

import bpy
from mathutils import Matrix
import numpy as np
from PIL import Image, ImageChops, ImageFilter

from video import style
from video.blender.geometry import BG, HEIGHT, WIDTH, X0, Y0, Stage, linear


def _gpu() -> None:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue
        prefs.refresh_devices()
        if any(device.type == backend for device in prefs.devices):
            for device in prefs.devices:
                device.use = device.type == backend
            return
    raise RuntimeError("No supported Cycles GPU found. Run with --device CPU here.")


def _material(kind):
    mat = bpy.data.materials.new(kind)
    mat.use_nodes = True
    mat.cycles.emission_sampling = "NONE"
    tree = mat.node_tree
    tree.nodes.clear()

    def node(kind_name, *inputs, **attrs):
        n = tree.nodes.new("ShaderNode" + kind_name)
        for key, value in attrs.items():
            setattr(n, key, value)
        for socket, arg in zip(n.inputs, inputs):
            if isinstance(arg, bpy.types.NodeSocket):
                tree.links.new(arg, socket)
            elif arg is not None:
                socket.default_value = arg
        return n

    rgb = node("Attribute", attribute_name="radiance").outputs["Color"]
    if kind != "surface":
        geom = node("NewGeometry")
        normal = geom.outputs["Normal"]
        incoming = geom.outputs["Incoming"]
        if kind == "pearl":
            light = node("VectorMath", normal, (0, 0, 1), operation="DOT_PRODUCT",
                         name="key").outputs["Value"]
            facing = node("Math", light, 0, operation="MAXIMUM").outputs[0]
            base = node("Math", facing, 1.0, 0.22, operation="MULTIPLY_ADD").outputs[0]
            gloss = node("VectorMath", normal, (0, 0, 1), operation="DOT_PRODUCT",
                         name="glint").outputs["Value"]
            gloss = node("Math", gloss, 0, operation="MAXIMUM").outputs[0]
            shine = node("Math", gloss, 26, operation="POWER").outputs[0]
            rgb = node("MixRGB", base, (0, 0, 0, 1), rgb).outputs[0]
            rgb = node("MixRGB", shine, rgb, (1.6, 1.6, 1.6, 1)).outputs[0]
        else:
            facing = node("VectorMath", normal, incoming, operation="DOT_PRODUCT").outputs["Value"]
            base = node("Math", facing, 0.42, 0.58, operation="MULTIPLY_ADD").outputs[0]
            rgb = node("MixRGB", base, (0, 0, 0, 1), rgb).outputs[0]
    emission = node("Emission", rgb, 1.0)
    node("OutputMaterial", emission.outputs[0])
    return mat


def _colors(data, rgb):
    attr = data.color_attributes.new(name="radiance", type="FLOAT_COLOR", domain="POINT")
    rgba = np.ones((len(rgb), 4), dtype=np.float32)
    rgba[:, :3] = linear(rgb)
    attr.data.foreach_set("color", rgba.ravel())


def _mesh(parts):
    data = bpy.data.meshes.new("instruments")
    xyz, rgb, tri = zip(*parts)
    offset = np.cumsum([0, *(len(v) for v in xyz[:-1])], dtype=np.int32)
    coords = np.concatenate(xyz).astype(np.float32)
    index = np.concatenate([f + i for f, i in zip(tri, offset)]).astype(np.int32)
    data.vertices.add(len(coords))
    data.vertices.foreach_set("co", coords.ravel())
    data.loops.add(index.size)
    data.loops.foreach_set("vertex_index", index.ravel())
    data.polygons.add(len(index))
    data.polygons.foreach_set("loop_start", np.arange(0, index.size, 3, dtype=np.int32))
    data.update()
    _colors(data, np.concatenate(rgb))
    return data


def _cloud(parts):
    # Native Cycles point primitives are exact spheres. One point for each
    # held-out row, with no tessellation, ordering by angle or density cut.
    data = bpy.data.pointclouds.new("windows")
    pos, rad, rgb = (np.concatenate(field) for field in zip(*parts))
    data.resize(len(pos))
    data.attributes["position"].data.foreach_set("vector", pos.astype(np.float32).ravel())
    radius = data.attributes.new("radius", "FLOAT", "POINT")
    radius.data.foreach_set("value", rad.astype(np.float32).ravel())
    _colors(data, rgb)
    return data


def _halo(im: Image.Image) -> Image.Image:
    # Two soft, additive emission halos. Keep the source pixel colours and
    # the neutral dark floor intact, including at the boundary of the stage.
    light = im.point([max(0, i - 48) for i in range(256)] * 3)
    small = light.resize((im.width // 3, im.height // 3), Image.Resampling.BILINEAR)
    halo = ImageChops.add(small.filter(ImageFilter.GaussianBlur(1.7)),
                          small.filter(ImageFilter.GaussianBlur(6.5)), scale=2.2)
    bright = ImageChops.screen(im, halo.resize(im.size, Image.Resampling.BILINEAR))
    return bright


class Studio:
    """One CPU or GPU Cycles scene reused by all frames of one worker."""

    def __init__(self, device: str, samples: int, height: int, tmp: Path) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        if device == "GPU":
            _gpu()
        render = scene.render
        render.engine = "CYCLES"
        render.threads_mode = "FIXED"
        render.threads = 1
        render.dither_intensity = 0
        render.image_settings.file_format = "PNG"
        render.image_settings.color_mode = "RGB"
        render.image_settings.compression = 5
        render.resolution_percentage = 100
        # Only the stage contains geometry. Trace it at native output density
        # and pad it, unscaled, to the full overlay canvas after bloom.
        scale = height / style.HEIGHT
        self.size = (round(style.WIDTH * scale), height)
        self.offset = (round(X0 * scale), round(Y0 * scale))
        render.resolution_x = round((X0 + WIDTH) * scale) - self.offset[0]
        render.resolution_y = round((Y0 + HEIGHT) * scale) - self.offset[1]
        render.filepath = str(tmp)
        scene.cycles.device = device
        scene.cycles.samples = samples
        scene.cycles.use_adaptive_sampling = False
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_use_gpu = device == "GPU"
        scene.cycles.denoising_quality = "FAST"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        scene.cycles.max_bounces = 0
        scene.cycles.use_light_tree = False
        scene.cycles.seed = 0
        scene.cycles.use_animated_seed = False
        scene.cycles.filter_width = 1.15
        scene.view_settings.view_transform = "Standard"
        scene.world = bpy.data.worlds.new("stage")
        scene.world.color = linear(BG)
        scene.world.use_nodes = True
        scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (*linear(BG), 1)
        cam = bpy.data.cameras.new("orbit")
        cam.type = "ORTHO"
        cam.ortho_scale = WIDTH
        cam.clip_end = 10000
        scene.camera = bpy.data.objects.new("camera", cam)
        scene.collection.objects.link(scene.camera)
        self.materials = {kind: _material(kind) for kind in ("surface", "matte", "pearl")}
        self.scene = scene
        self.tmp = tmp

    def _render(self, stage: Stage) -> Image.Image:
        lo, hi = stage.bounds()
        if np.any(np.maximum(-lo, hi) > np.array([WIDTH, HEIGHT]) / 2 - 2):
            raise ValueError(f"Geometry outside safe stage: {lo} to {hi}")
        self.scene.camera.matrix_world = Matrix(stage.basis.T.tolist()).to_4x4()
        self.scene.camera.location = stage.eye * 3000
        nodes = self.materials["pearl"].node_tree.nodes
        nodes["key"].inputs[1].default_value = stage.light
        half = stage.light + stage.eye
        nodes["glint"].inputs[1].default_value = half / np.linalg.norm(half)
        objects = []
        for name, parts in (("surface", stage.meshes), *stage.particles.items()):
            if not parts:
                continue
            data = _mesh(parts) if name == "surface" else _cloud(parts)
            data.materials.append(self.materials[name])
            obj = bpy.data.objects.new(name, data)
            self.scene.collection.objects.link(obj)
            objects.append(obj)
        try:
            bpy.ops.render.render(write_still=True)
            with Image.open(self.tmp) as raw:
                return raw.convert("RGB")
        finally:
            for obj in objects:
                data = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                library = (bpy.data.meshes if isinstance(data, bpy.types.Mesh)
                           else bpy.data.pointclouds)
                library.remove(data)

    def frame(self, layers: list[tuple[Stage, float]]) -> Image.Image:
        """Render one frame, dissolving separate exposures without moving data."""
        img = self._render(layers[0][0])
        for stage, weight in layers[1:]:
            img = Image.blend(img, self._render(stage), weight)
        out = Image.new("RGB", self.size, style.BACKGROUND)
        out.paste(_halo(img), self.offset)
        return out
