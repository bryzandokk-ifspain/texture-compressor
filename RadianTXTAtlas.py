bl_info = {
    "name": "RadianTXT Texture Atlas",
    "author": "RadianTXT",
    "version": (2, 3, 0),
    "blender": (4, 4, 0),
    "location": "View3D > Sidebar > RadianTXT",
    "description": "Bake selected mesh objects into one shared texture atlas and material",
    "category": "Material",
}

import bpy
import bmesh
import math
import os
import time
import numpy as np
from bpy.props import EnumProperty, IntProperty, StringProperty, PointerProperty

ATLAS = "RadianTXT_Texture_Atlas"
ATLAS_UV = "RadianTXT_Atlas_UV"

# Principled inputs that are preserved: (socket, suffix, is_color)
CHANNELS = (
    ("Base Color", "", True),
    ("Alpha", "_alpha", False),
    ("Roughness", "_roughness", False),
    ("Metallic", "_metallic", False),
    ("Specular IOR Level", "_specular", False),
    ("Transmission Weight", "_transmission", False),
    ("Emission Color", "_emission", True),
)

# Nodes whose result depends on more than the UVs: those faces can't share space.
UNIQUE_NODES = {
    'NEW_GEOMETRY', 'ATTRIBUTE', 'VERTEX_COLOR', 'OBJECT_INFO', 'GROUP',
    'AMBIENT_OCCLUSION', 'TEX_NOISE', 'TEX_VORONOI', 'TEX_WAVE', 'TEX_MUSGRAVE',
    'TEX_MAGIC', 'TEX_CHECKER', 'TEX_BRICK', 'TEX_GRADIENT', 'TEX_WHITE_NOISE',
}


def find_output(tree):
    outputs = [n for n in tree.nodes if n.type == 'OUTPUT_MATERIAL']
    return next((n for n in outputs if n.is_active_output),
                outputs[0] if outputs else None)


def find_principled(material):
    if not material or not material.use_nodes:
        return None
    out = find_output(material.node_tree)
    if out and out.inputs["Surface"].is_linked:
        node = out.inputs["Surface"].links[0].from_node
        if node.type == 'BSDF_PRINCIPLED':
            return node
    return next((n for n in material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)


def material_info(material):
    info = {"tex": None, "unique": False, "wrap": True, "closest": False}
    if not material or not material.use_nodes:
        return info
    width = height = 0
    scale_u = scale_v = 1.0
    for node in material.node_tree.nodes:
        if node.type in UNIQUE_NODES:
            info["unique"] = True
        elif node.type == 'TEX_COORD':
            if any(o.is_linked and o.name != 'UV' for o in node.outputs):
                info["unique"] = True
        elif node.type in {'MAPPING', 'VECT_MATH'}:
            info["wrap"] = False
            if node.type == 'MAPPING':
                s = node.inputs["Scale"].default_value
                scale_u, scale_v = max(abs(s[0]), 1e-3), max(abs(s[1]), 1e-3)
        elif node.type == 'TEX_IMAGE' and node.image and node.outputs[0].is_linked | node.outputs[1].is_linked:
            width = max(width, node.image.size[0])
            height = max(height, node.image.size[1])
            info["wrap"] &= node.extension == 'REPEAT'
            info["closest"] |= node.interpolation == 'Closest'
            info["unique"] |= node.projection != 'FLAT'
    if width:
        info["tex"] = (width * scale_u, height * scale_v)
    return info


def face_material(obj, index):
    slots = obj.material_slots
    return slots[min(index, len(slots) - 1)].material if slots else None


def source_uv_name(mesh):
    layers = [l for l in mesh.uv_layers if l.name != ATLAS_UV] or list(mesh.uv_layers)
    for layer in layers:
        if layer.active_render:
            return layer.name
    return layers[0].name if layers else None


def planar(mesh, poly):
    """Flat 2D coordinates of a face (for faces that need their own space)."""
    normal = poly.normal
    axis = normal.orthogonal().normalized()
    other = normal.cross(axis)
    points = [mesh.vertices[v].co for v in poly.vertices]
    return [(p.dot(axis), p.dot(other)) for p in points]


class Unsupported(Exception):
    """A node setup the fast method can't reproduce; Cycles is used instead."""


def to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0.0031308) ** (1 / 2.4) - 0.055)


def sample(node, uv, cache):
    """Read an image texture at the given UV grid, returned as linear RGBA."""
    image = node.image
    if image not in cache:
        w, h = image.size
        if not w or node.projection != 'FLAT':
            raise Unsupported("imagen vacía o proyección especial")
        data = np.empty(w * h * image.channels, np.float32)
        image.pixels.foreach_get(data)
        data = data.reshape(h, w, image.channels)
        rgba = np.ones((h, w, 4), np.float32)
        rgba[..., :3] = data[..., :3] if image.channels >= 3 else data[..., :1]
        if image.channels in (2, 4):
            rgba[..., 3] = data[..., -1]
        srgb = image.colorspace_settings.name == 'sRGB' and not image.is_float
        if not image.is_float:
            rgba = np.round(rgba * 255).astype(np.uint8)
        cache[image] = (rgba, srgb)
    src, srgb = cache[image]
    h, w = src.shape[:2]

    def fetch(yy, xx):
        value = src[yy, xx]
        if value.dtype == np.uint8:
            value = value.astype(np.float32) / 255
        if srgb:
            value[..., :3] = to_linear(value[..., :3])
        return value
    if node.extension == 'REPEAT':
        wrap = lambda i, n: i % n
    elif node.extension == 'EXTEND':
        wrap = lambda i, n: np.clip(i, 0, n - 1)
    else:
        raise Unsupported("extensión " + node.extension)
    x, y = uv[..., 0] * w, uv[..., 1] * h
    if node.interpolation == 'Closest':
        return fetch(wrap(np.floor(y + 1e-4).astype(int), h), wrap(np.floor(x + 1e-4).astype(int), w))
    x, y = x - 0.5, y - 0.5
    x0, y0 = np.floor(x + 1e-4).astype(int), np.floor(y + 1e-4).astype(int)
    fx = np.clip(x - x0, 0, 1)[..., None].astype(np.float32)
    fy = np.clip(y - y0, 0, 1)[..., None].astype(np.float32)
    xa, xb, ya, yb = wrap(x0, w), wrap(x0 + 1, w), wrap(y0, h), wrap(y0 + 1, h)
    return ((fetch(ya, xa) * (1 - fx) + fetch(ya, xb) * fx) * (1 - fy)
            + (fetch(yb, xa) * (1 - fx) + fetch(yb, xb) * fx) * fy)


def evaluate(socket, uv, vcolor, cache):
    """Value of a node input over a UV grid (RGBA, or one RGBA if constant)."""
    if not socket.is_linked:
        value = socket.default_value
        if hasattr(value, "__len__"):
            return np.array((*value[:3], 1), np.float32)
        return np.array((value, value, value, 1), np.float32)
    link = socket.links[0]
    node, out = link.from_node, link.from_socket
    get = lambda s: evaluate(s, uv, vcolor, cache)
    inputs = [i for i in node.inputs if i.enabled]

    if node.type == 'REROUTE':
        return get(node.inputs[0])
    if node.type == 'TEX_IMAGE' and node.image:
        coords = uv
        if node.inputs["Vector"].is_linked:
            coords = coordinates(node.inputs["Vector"], uv)
        result = sample(node, coords, cache)
        return np.repeat(result[..., 3:], 4, -1) if out.name == 'Alpha' else result
    if node.type in {'RGB', 'VALUE'}:
        value = out.default_value
        if hasattr(value, "__len__"):
            return np.array((*value[:3], 1), np.float32)
        return np.array((value, value, value, 1), np.float32)
    if node.type == 'VERTEX_COLOR' or (node.type == 'ATTRIBUTE' and out.name in {'Color', 'Vector'}):
        if vcolor is None:
            raise Unsupported("color de vértice degradado")
        alpha = out.name == 'Alpha'
        return np.array((vcolor[3],) * 4 if alpha else vcolor, np.float32)
    if node.type in {'MIX', 'MIX_RGB'} and node.blend_type in {'MIX', 'MULTIPLY'}:
        factor, a, b = (get(s) for s in inputs[:3])
        f = np.clip(factor[..., :1], 0, 1)
        mixed = a * b if node.blend_type == 'MULTIPLY' else b
        return a * (1 - f) + mixed * f
    if node.type in {'MATH', 'VECT_MATH'} and node.operation == 'MULTIPLY' \
            and not getattr(node, "use_clamp", False):
        return get(inputs[0]) * get(inputs[1])
    raise Unsupported("nodo " + node.bl_label)


def coordinates(socket, uv):
    node, out = socket.links[0].from_node, socket.links[0].from_socket
    if node.type == 'REROUTE':
        return coordinates(node.inputs[0], uv)
    if node.type == 'UVMAP' or (node.type == 'TEX_COORD' and out.name == 'UV'):
        return uv
    if node.type == 'MAPPING' and node.vector_type == 'POINT':
        if any(node.inputs[n].is_linked for n in ("Location", "Rotation", "Scale")):
            raise Unsupported("Mapping animado o conectado")
        base = coordinates(node.inputs["Vector"], uv) if node.inputs["Vector"].is_linked else uv
        loc, rot, scale = (node.inputs[n].default_value for n in ("Location", "Rotation", "Scale"))
        if abs(rot[0]) + abs(rot[1]) > 1e-6:
            raise Unsupported("rotación 3D en Mapping")
        x, y = base[..., 0] * scale[0], base[..., 1] * scale[1]
        c, s = math.cos(rot[2]), math.sin(rot[2])
        return np.stack((c * x - s * y + loc[0], s * x + c * y + loc[1]), -1)
    raise Unsupported("coordenadas " + node.bl_label)


def channel_value(material, name, uv, vcolor, cache):
    node = find_principled(material)
    value = evaluate(node.inputs[name], uv, vcolor, cache)
    if name == "Emission Color":
        value = value * evaluate(node.inputs["Emission Strength"], uv, vcolor, cache)[..., :1]
    return value


def check_fast(materials, cache):
    """Raises Unsupported if any material needs Cycles."""
    for mat in materials:
        try:
            check_material(mat, cache)
        except Unsupported as why:
            raise Unsupported(f"material '{getattr(mat, 'name', 'vacío')}': {why}")


def check_material(mat, cache):
        node = find_principled(mat)
        out = find_output(mat.node_tree) if node else None
        if not out or not out.inputs["Surface"].is_linked \
                or out.inputs["Surface"].links[0].from_node != node:
            raise Unsupported("material sin Principled directo")
        if node.inputs["Normal"].is_linked:
            raise Unsupported("mapa de normales")
        for name, _, _ in CHANNELS:
            channel_value(mat, name, np.zeros((1, 1, 2)), (1, 1, 1, 1), cache)


def face_colors(mesh):
    """One color per face, or None where the face has a gradient."""
    attr = mesh.color_attributes.active_color
    if attr is None:
        return None
    result = []
    for poly in mesh.polygons:
        ids = poly.loop_indices if attr.domain == 'CORNER' else poly.vertices
        values = np.array([tuple(attr.data[i].color) for i in ids])
        result.append(tuple(np.round(values[0], 4)) if np.ptp(values, axis=0).max() < 0.004 else None)
    return result


def compose(charts, rects, pad, size, name, is_color, cache):
    """Build one atlas map with numpy, straight from the source textures."""
    atlas = np.zeros((size, size, 4), np.float32)
    for count, (key, chart) in enumerate(charts.items()):
        if count % 50 == 0:
            yield count / len(charts)
        x, y, w, h = rects[key]
        mat, vcolor = chart["material"], chart["vcolor"]
        start, span = chart["source"]
        u = start[0] + (np.arange(-pad, w + pad) + 0.5) / w * span[0]
        v = start[1] + (np.arange(-pad, h + pad) + 0.5) / h * span[1]
        step = max(1, 65536 // len(u))
        for row in range(0, len(v), step):
            uv = np.stack(np.meshgrid(u, v[row:row + step]), -1)
            value = channel_value(mat, name, uv, vcolor, cache)
            block = atlas[y - pad + row:y - pad + row + len(uv), x - pad:x + w + pad]
            block[...] = value
            block[..., 3] = 1
            if len(v) > step:
                yield count / len(charts)
    if is_color:
        for row in range(0, size, 256):  # in strips, to save memory
            part = atlas[row:row + 256, :, :3]
            part[...] = to_srgb(np.clip(part, 0, 1))
            yield 1.0
    return np.clip(atlas, 0, 1, out=atlas)


def build_charts(objects, fast):
    """One chart per distinct piece of texture. Identical faces share a chart."""
    charts, faces, cache = {}, [], {}
    for obj in objects:
        mesh = obj.data
        uv_name = source_uv_name(mesh)
        uvs = mesh.uv_layers[uv_name].data if uv_name else None
        colors = face_colors(mesh) if fast else None
        for number, poly in enumerate(mesh.polygons):
            if number % 500 == 0:
                yield number / len(mesh.polygons)
            mat = face_material(obj, poly.material_index)
            if mat not in cache:
                cache[mat] = material_info(mat)
            info = cache[mat]
            pts = [tuple(uvs[i].uv) for i in poly.loop_indices] if uvs else []
            flat = not pts or min(np.ptp(np.array(pts), axis=0)) < 1e-6
            unique = not fast and (info["unique"] or (info["tex"] and flat))
            vcolor = colors[poly.index] if colors else (1, 1, 1, 1)
            if fast and vcolor is None and any(
                    n.type in {'VERTEX_COLOR', 'ATTRIBUTE'} for n in mat.node_tree.nodes):
                raise Unsupported("color de vértice degradado")
            if not fast:
                vcolor = None
            source = ((0.0, 0.0), (0.0, 0.0))

            if unique:
                pts = planar(mesh, poly)
                lo = np.min(pts, axis=0)
                span = np.maximum(np.ptp(pts, axis=0), 1e-6)
                density = max(info["tex"] or (64, 64))
                size = np.clip(span * density, 4, 1024)
                key = (obj.name, poly.index)
                local = (np.array(pts) - lo) / span
            elif info["tex"]:
                arr = np.array(pts)
                lo = arr.min(axis=0)
                if info["wrap"]:
                    lo = np.floor(lo + 1e-5)
                rel = arr - lo
                low, high = rel.min(axis=0), rel.max(axis=0)
                span = np.maximum(high - low, 1e-6)
                size = span * info["tex"]
                source = (lo + low, span)
                key = (mat, vcolor, tuple(np.round(np.r_[low, high], 4)))
                local = (rel - low) / span
            else:
                # Solid color material: every face can use one tiny block.
                n = poly.loop_total
                local = np.array([(0.5 + 0.5 * math.cos(2 * math.pi * i / n),
                                   0.5 + 0.5 * math.sin(2 * math.pi * i / n)) for i in range(n)])
                size = np.array((8.0, 8.0))
                key = (mat, vcolor, "solid")

            chart = charts.setdefault(key, {"size": size, "reps": set(), "material": mat,
                                            "vcolor": vcolor, "source": source})
            signature = tuple(sorted(map(tuple, np.round(local, 3))))
            is_rep = signature not in chart["reps"]
            chart["reps"].add(signature)
            faces.append((obj, poly.index, key, local, is_rep))
    return charts, faces, cache


def pack(charts, size, pad):
    """Shelf packing. Finds the largest scale (max 1.0 = original detail) that fits."""
    order = sorted(charts, key=lambda k: -charts[k]["size"][1])

    total = np.array([charts[k]["size"] for k in order], dtype=float)

    def attempt(scale):
        if np.prod(np.maximum(np.ceil(total * scale - 1e-4), 2) + 2 * pad, axis=1).sum() > size * size:
            return None
        x = y = shelf = 0
        rects = {}
        for key in order:
            w, h = (max(2, int(math.ceil(v * scale - 1e-4))) for v in charts[key]["size"])
            if x + w + 2 * pad > size:
                x, y, shelf = 0, y + shelf, 0
            if w + 2 * pad > size or y + h + 2 * pad > size:
                return None
            rects[key] = (x + pad, y + pad, w, h)
            x += w + 2 * pad
            shelf = max(shelf, h + 2 * pad)
        return rects

    rects = attempt(1.0)
    if rects:
        return rects, 1.0, pad
    low, high, best = 0.0, 1.0, None
    for _ in range(18):
        yield 0
        mid = (low + high) / 2
        result = attempt(mid)
        if result:
            low, best = mid, (result, mid, pad)
        else:
            high = mid
    if best and (best[1] > 0.7 or pad <= 1):
        return best
    if pad > 1:
        return (yield from pack(charts, size, pad // 2))
    raise RuntimeError("Demasiadas caras para esta resolución. Usa 4096 u 8192.")


def new_image(name, size, is_color):
    old = bpy.data.images.get(name)
    if old:
        old.name = name + "_old"
    image = bpy.data.images.new(name, size, size, alpha=True)
    image.generated_color = (0, 0, 0, 0)
    if not is_color:
        image.colorspace_settings.name = 'Non-Color'
    return image


def read_pixels(image):
    data = np.empty(image.size[0] * image.size[1] * 4, dtype=np.float32)
    image.pixels.foreach_get(data)
    return data


def constant_value(materials, socket_name):
    """The value shared by all materials, or None if it has to be baked."""
    values = []
    for mat in materials:
        node = find_principled(mat)
        if node is None:
            if socket_name == "Base Color":
                return None
            continue
        if socket_name == "Emission Color":
            strength = node.inputs["Emission Strength"]
            if not strength.is_linked and strength.default_value == 0:
                values.append((0, 0, 0))
                continue
        socket = node.inputs[socket_name]
        if socket.is_linked:
            return None
        value = socket.default_value
        values.append(tuple(value)[:3] if hasattr(value, "__len__") else (value,))
    if not values:
        return (0, 0, 0) if socket_name == "Emission Color" else None
    return values[0] if len(set(values)) == 1 else None


def bake_copy(material, image, socket_name):
    """Temporary copy of a material that emits the requested channel unlit."""
    copy = material.copy() if material else bpy.data.materials.new("RadianTXT_tmp")
    copy.use_nodes = True
    tree = copy.node_tree
    principled = find_principled(copy)
    out = find_output(tree) or tree.nodes.new("ShaderNodeOutputMaterial")

    target = tree.nodes.new("ShaderNodeTexImage")
    target.image = image
    tree.nodes.active = target
    if socket_name == "Normal":
        return copy

    emit = tree.nodes.new("ShaderNodeEmission")
    color = emit.inputs["Color"]
    source = principled.inputs[socket_name] if principled else None
    if source is None and socket_name == "Base Color":
        source = next((n.inputs["Color"] for n in tree.nodes
                       if n != emit and "Color" in n.inputs), None)
        if source is None:
            color.default_value = (0.8, 0.8, 0.8, 1)

    if source is not None:
        if source.is_linked:
            tree.links.new(source.links[0].from_socket, color)
        else:
            value = source.default_value
            color.default_value = (*value[:3], 1) if hasattr(value, "__len__") else (value,) * 3 + (1,)
    elif socket_name != "Base Color":
        color.default_value = (0, 0, 0, 1)

    if socket_name == "Emission Color" and principled:
        strength = principled.inputs["Emission Strength"]
        if strength.is_linked:
            tree.links.new(strength.links[0].from_socket, emit.inputs["Strength"])
        else:
            emit.inputs["Strength"].default_value = strength.default_value

    tree.links.new(emit.outputs[0], out.inputs["Surface"])
    return copy


def set_atlas_uvs(mesh, placement, size):
    layer = mesh.uv_layers.get(ATLAS_UV) or mesh.uv_layers.new(name=ATLAS_UV)
    if layer is None:
        raise RuntimeError(f"'{mesh.name}' ya tiene 8 mapas UV. Borra uno.")
    data = mesh.uv_layers[ATLAS_UV].data
    uvs = np.zeros((len(mesh.loops), 2), np.float32)
    for poly in mesh.polygons:
        (x, y, w, h), local = placement[poly.index]
        start = poly.loop_start
        uvs[start:start + len(local)] = (np.asarray(local) * (w, h) + (x, y)) / size
    data.foreach_set("uv", uvs.ravel())


def tag(job, start, end, text):
    """Turn a job's 0-1 progress into an overall percentage; returns its result."""
    while True:
        try:
            fraction = next(job)
        except StopIteration as done:
            return done.value
        yield start + (end - start) * fraction, text


class RADIANTXT_AtlasSettings(bpy.types.PropertyGroup):
    resolution: EnumProperty(
        name="Max Resolution",
        items=[(s, f"{s} × {s}", f"{s} pixel atlas") for s in ('1024', '2048', '4096', '8192')],
        default='4096',
    )
    margin: IntProperty(name="Bake Margin", default=4, min=1, max=32,
                        description="Padding around each piece, in pixels")
    allow_cycles: bpy.props.BoolProperty(
        name="Permitir Cycles (lento)", default=False,
        description="Hornear con Cycles si hay nodos no soportados. Puede congelar Blender")
    export_path: StringProperty(name="PNG Export Path", subtype='FILE_PATH',
                                default="//RadianTXT_Texture_Atlas.png")


class RADIANTXT_OT_LoadAtlas(bpy.types.Operator):
    bl_idname = "radiantxt.load_texture_atlas"
    bl_label = "Load"
    bl_description = "Create one texture atlas and one shared material for selected mesh objects"
    bl_options = {'REGISTER', 'UNDO'}

    def invoke(self, context, event):
        self._job = self.run(context)
        wm = context.window_manager
        wm.progress_begin(0, 100)
        self._timer = wm.event_timer_add(0.01, window=context.window)
        wm.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'ESC':
            self._job.close()  # runs the cleanup in run()
            return self.stop(context, {'CANCELLED'})
        if event.type != 'TIMER':
            return {'RUNNING_MODAL'}
        end = time.time() + 0.1
        try:
            while time.time() < end:
                percent, text = next(self._job)
        except StopIteration as done:
            return self.stop(context, done.value)
        context.window_manager.progress_update(percent)
        context.workspace.status_text_set(f"RadianTXT: {text} {percent:.0f}%  (Esc cancela)")
        return {'RUNNING_MODAL'}

    def stop(self, context, result):
        context.window_manager.event_timer_remove(self._timer)
        context.window_manager.progress_end()
        context.workspace.status_text_set(None)
        return result

    def execute(self, context):
        job = self.run(context)
        while True:
            try:
                next(job)
            except StopIteration as done:
                return done.value

    def run(self, context):
        settings = context.scene.radiantxt_atlas_settings
        objects = [o for o in context.selected_objects if o.type == 'MESH' and o.data.polygons]
        if not objects:
            self.report({'ERROR'}, "Selecciona al menos un objeto mesh.")
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        scene = context.scene
        wm = context.window_manager
        size = int(settings.resolution)
        old_engine = scene.render.engine
        old_selected = list(context.selected_objects)
        old_active = context.view_layer.objects.active
        temp_objects, temp_materials, hidden = [], [], []

        try:
            start_time = time.time()
            yield 0, "leyendo materiales"
            cache, reason = {}, ""
            try:
                used = {face_material(o, p.material_index) for o in objects for p in o.data.polygons}
                check_fast(used, cache)
                charts_job = build_charts(objects, True)
                fast = True
                charts, faces, infos = yield from tag(charts_job, 5, 30, "analizando caras")
            except Unsupported as why:
                if not settings.allow_cycles:
                    wm.clipboard = f"RadianTXT no pudo copiar: {why}"
                    raise RuntimeError(f"{why} (mensaje copiado, pégalo en el chat)")
                reason, fast = str(why), False
                print("RadianTXT: usando Cycles (lento) por:", reason)
                charts, faces, infos = yield from tag(build_charts(objects, False), 5, 30, "analizando caras")

            # Use the smallest atlas that keeps full detail (the setting is the maximum).
            for candidate in [c for c in (512, 1024, 2048, 4096, 8192) if c <= size]:
                try:
                    rects, scale, pad = yield from tag(
                        pack(charts, candidate, settings.margin), 30, 35, "acomodando piezas")
                except RuntimeError:
                    if candidate == size:
                        raise
                    continue
                if scale >= 1:
                    break
            size = candidate

            placement = {obj: {} for obj in objects}
            reps = {obj: set() for obj in objects}
            for obj, index, key, local, is_rep in faces:
                placement[obj][index] = (rects[key], local)
                if is_rep:
                    reps[obj].add(index)

            materials = list(infos)
            constants = {name: constant_value(materials, name) for name, _, _ in CHANNELS}
            jobs = [c for c in CHANNELS if constants[c[0]] is None]
            principled = [p for p in map(find_principled, materials) if p]
            if any(p.inputs["Normal"].is_linked for p in principled):
                jobs.append(("Normal", "_normal", False))

            # Temporary objects that only contain one face of each repeated piece.
            for obj in ([] if fast else objects):
                if not reps[obj]:
                    continue
                temp = obj.copy()
                temp.data = obj.data.copy()
                context.collection.objects.link(temp)
                temp_objects.append(temp)
                temp.modifiers.clear()
                source = source_uv_name(temp.data)
                set_atlas_uvs(temp.data, placement[obj], size)
                temp.data.uv_layers.active = temp.data.uv_layers[ATLAS_UV]
                if source:
                    temp.data.uv_layers[source].active_render = True
                slot_materials = [s.material for s in obj.material_slots] or [None]
                temp.data.materials.clear()
                for mat in slot_materials:
                    temp.data.materials.append(mat)
                for poly, original in zip(temp.data.polygons, obj.data.polygons):
                    poly.material_index = min(original.material_index, len(slot_materials) - 1)
                for slot in temp.material_slots:
                    slot.link = 'DATA'
                bm = bmesh.new()
                bm.from_mesh(temp.data)
                bm.faces.ensure_lookup_table()
                extra = [f for i, f in enumerate(bm.faces) if i not in reps[obj]]
                bmesh.ops.delete(bm, geom=extra, context='FACES')
                bm.to_mesh(temp.data)
                bm.free()

            # Hide the originals so they don't interfere with the bake.
            for obj in ([] if fast else objects):
                hidden.append((obj, obj.hide_render))
                obj.hide_render = True

            if not fast:
                scene.render.engine = 'CYCLES'
            old_samples = scene.cycles.samples
            scene.cycles.samples = 4
            bake = scene.render.bake
            bake.margin = pad
            bake.margin_type = 'EXTEND'
            bake.use_clear = False
            bake.use_selected_to_active = False
            bake.target = 'IMAGE_TEXTURES'
            bake.normal_space = 'TANGENT'

            originals = [[s.material for s in t.material_slots] for t in temp_objects]
            images = {}
            for step, (socket_name, suffix, is_color) in enumerate(jobs):
                image = new_image(ATLAS + suffix, size, is_color)
                images[socket_name] = image
                if fast:
                    part = 55 / len(jobs)
                    pixels = yield from tag(
                        compose(charts, rects, pad, size, socket_name, is_color, cache),
                        35 + step * part, 35 + (step + 1) * part, "creando textura")
                    image.pixels.foreach_set(pixels.ravel())
                    del pixels
                for temp, mats in zip(temp_objects, originals):
                    for i, mat in enumerate(mats):
                        copy = bake_copy(mat, image, socket_name)
                        temp_materials.append(copy)
                        temp.material_slots[i].material = copy
                    bpy.ops.object.select_all(action='DESELECT')
                    temp.select_set(True)
                    context.view_layer.objects.active = temp
                    yield 50, "horneando con Cycles"
                    bpy.ops.object.bake(type='NORMAL' if socket_name == "Normal" else 'EMIT')
                image.update()
            scene.cycles.samples = old_samples

            # The base color PNG carries the transparency in its alpha channel.
            base = images.get("Base Color")
            if base is None:
                base = new_image(ATLAS, size, True)
                rgb = [c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
                       for c in constants["Base Color"]]
                base.pixels.foreach_set(np.tile(np.array((*rgb, 1), np.float32), size * size))
                images["Base Color"] = base
            if "Alpha" in images:
                pixels = read_pixels(base)
                alpha = read_pixels(images["Alpha"])
                pixels[3::4] = alpha[0::4]
                base.alpha_mode = 'CHANNEL_PACKED'
                base.pixels.foreach_set(pixels)
                bpy.data.images.remove(images.pop("Alpha"))
            base.update()

            shared = self.create_material(materials, infos, images, constants, principled)

            # Everything worked: now replace the meshes (originals stay untouched until here).
            yield 92, "aplicando al modelo"
            for obj in objects:
                mesh = obj.data.copy()
                set_atlas_uvs(mesh, placement[obj], size)
                for name in [l.name for l in mesh.uv_layers if l.name != ATLAS_UV]:
                    mesh.uv_layers.remove(mesh.uv_layers[name])
                mesh.uv_layers[ATLAS_UV].active_render = True
                for mat in (s.material for s in obj.material_slots):
                    if mat:
                        mat.use_fake_user = True
                mesh.materials.clear()
                mesh.materials.append(shared)
                for poly in mesh.polygons:
                    poly.material_index = 0
                obj.data = mesh
                for slot in obj.material_slots:
                    slot.link = 'DATA'

            for image in images.values():
                image.pack()

            seconds = time.time() - start_time
            method = "rápido" if fast else f"Cycles por: {reason}"
            self.report({'INFO'} if scale > 0.99 and fast else {'WARNING'},
                        f"Atlas {size}px listo en {seconds:.1f}s ({method}), {scale:.0%} del detalle.")
            return {'FINISHED'}

        except Exception as exc:
            self.report({'ERROR'}, f"Atlas generation failed: {exc}")
            return {'CANCELLED'}

        finally:
            for obj, value in hidden:
                obj.hide_render = value
            for temp in temp_objects:
                mesh = temp.data
                bpy.data.objects.remove(temp)
                bpy.data.meshes.remove(mesh)
            for mat in temp_materials:
                bpy.data.materials.remove(mat)
            scene.render.engine = old_engine
            bpy.ops.object.select_all(action='DESELECT')
            for obj in old_selected:
                obj.select_set(True)
            context.view_layer.objects.active = old_active

    def create_material(self, materials, infos, images, constants, principled):
        material = bpy.data.materials.new("RadianTXT_Atlas_Material")
        material.use_nodes = True
        tree = material.node_tree
        tree.nodes.clear()
        out = tree.nodes.new("ShaderNodeOutputMaterial")
        out.location = (300, 0)
        bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
        tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        closest = any(i["closest"] for i in infos.values())

        for name, value in constants.items():
            if value is not None and name != "Base Color":
                socket = bsdf.inputs[name]
                socket.default_value = (*value, 1) if len(value) == 3 else value[0]
        if principled:
            bsdf.inputs["IOR"].default_value = float(np.median(
                [p.inputs["IOR"].default_value for p in principled]))

        for row, (name, image) in enumerate(images.items()):
            node = tree.nodes.new("ShaderNodeTexImage")
            node.image = image
            node.location = (-500, 300 - row * 300)
            node.interpolation = 'Closest' if closest else 'Linear'
            if name == "Normal":
                normal = tree.nodes.new("ShaderNodeNormalMap")
                normal.location = (-200, node.location.y)
                tree.links.new(node.outputs["Color"], normal.inputs["Color"])
                tree.links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])
            else:
                tree.links.new(node.outputs["Color"], bsdf.inputs[name])
                if name == "Base Color" and constants["Alpha"] is None:
                    tree.links.new(node.outputs["Alpha"], bsdf.inputs["Alpha"])
        if "Emission Color" in images or any(constants["Emission Color"] or ()):
            bsdf.inputs["Emission Strength"].default_value = 1.0

        sources = [m for m in materials if m]
        if constants["Alpha"] is None or constants["Alpha"][0] < 1:
            blended = any(m.surface_render_method == 'BLENDED' for m in sources)
            material.surface_render_method = 'BLENDED' if blended else 'DITHERED'
        material.use_backface_culling = bool(sources) and all(m.use_backface_culling for m in sources)
        return material


class RADIANTXT_OT_ExportAtlas(bpy.types.Operator):
    bl_idname = "radiantxt.export_texture_atlas"
    bl_label = "Export Texture"
    bl_description = "Save the atlas PNG (plus any extra maps) from the active object"

    filepath: StringProperty(subtype='FILE_PATH')

    def invoke(self, context, event):
        self.filepath = bpy.path.abspath(context.scene.radiantxt_atlas_settings.export_path)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        obj = context.active_object
        mat = obj.active_material if obj else None
        if not mat or not mat.name.startswith("RadianTXT_Atlas_Material"):
            mat = next((m for m in reversed(bpy.data.materials)
                        if m.name.startswith("RadianTXT_Atlas_Material")), None)
        if mat is None:
            self.report({'ERROR'}, "No hay atlas. Presiona Load primero.")
            return {'CANCELLED'}

        root = os.path.splitext(self.filepath)[0]
        count = 0
        for node in mat.node_tree.nodes:
            if node.type != 'TEX_IMAGE' or not node.image:
                continue
            # "RadianTXT_Texture_Atlas_roughness.001" -> "_roughness"
            suffix = node.image.name.split('.')[0].replace(ATLAS, "")
            node.image.filepath_raw = f"{root}{suffix}.png"
            node.image.file_format = 'PNG'
            node.image.save()
            count += 1
        self.report({'INFO'}, f"{count} textura(s) exportadas en {os.path.dirname(root)}")
        return {'FINISHED'}


class RADIANTXT_PT_AtlasPanel(bpy.types.Panel):
    bl_label = "RadianTXT Texture Atlas"
    bl_idname = "RADIANTXT_PT_texture_atlas"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RadianTXT"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.radiantxt_atlas_settings
        layout.label(text="Selected mesh objects will share one atlas.")
        layout.prop(settings, "resolution")
        layout.prop(settings, "margin")
        layout.prop(settings, "allow_cycles")
        layout.separator()
        layout.operator("radiantxt.load_texture_atlas", icon='FILE_REFRESH')
        layout.operator("radiantxt.export_texture_atlas", icon='IMAGE')


classes = (RADIANTXT_AtlasSettings, RADIANTXT_OT_LoadAtlas,
           RADIANTXT_OT_ExportAtlas, RADIANTXT_PT_AtlasPanel)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.radiantxt_atlas_settings = PointerProperty(type=RADIANTXT_AtlasSettings)


def unregister():
    del bpy.types.Scene.radiantxt_atlas_settings
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
