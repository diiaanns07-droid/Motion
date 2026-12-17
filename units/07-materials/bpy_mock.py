"""Strict stand-in for the subset of bpy that unit 07 uses. Tests only.

It mirrors the Blender behaviour a material library depends on: node type
names, socket names, identifiers, types, defaults and availability, enum
validation, link rules, unique names, colour ramp sorting and ID custom
properties. Anything else (bpy.ops, bpy.context, scenes, worlds, objects)
raises, so a test run also proves the library never touches it.

Profiles: "3.6" (legacy Principled names), "4.2" (4.x sockets, tree created
by use_nodes) and "5.x" (tree created with the material, no blend_method).
"""
F, V, C, S, INT, BOOL = "VALUE", "VECTOR", "RGBA", "SHADER", "INT", "BOOLEAN"
PROFILES = ("3.6", "4.2", "5.x")
ZERO3 = (0.0, 0.0, 0.0)


class MockError(RuntimeError):
    """Something real Blender would reject or silently ignore."""


MATH_OPS = ("ADD SUBTRACT MULTIPLY DIVIDE MULTIPLY_ADD POWER LOGARITHM SQRT INVERSE_SQRT ABSOLUTE "
            "EXPONENT MINIMUM MAXIMUM LESS_THAN GREATER_THAN SIGN COMPARE SMOOTH_MIN SMOOTH_MAX ROUND "
            "FLOOR CEIL TRUNC FRACT MODULO FLOORED_MODULO WRAP SNAP PINGPONG SINE COSINE TANGENT ARCSINE "
            "ARCCOSINE ARCTANGENT ARCTAN2 SINH COSH TANH RADIANS DEGREES").split()
MATH_UNARY = set("SQRT INVERSE_SQRT ABSOLUTE EXPONENT SIGN ROUND FLOOR CEIL TRUNC FRACT SINE COSINE "
                 "TANGENT ARCSINE ARCCOSINE ARCTANGENT SINH COSH TANH RADIANS DEGREES".split())
MATH_TERNARY = {"MULTIPLY_ADD", "COMPARE", "SMOOTH_MIN", "SMOOTH_MAX", "WRAP"}
VMATH_OPS = ("ADD SUBTRACT MULTIPLY DIVIDE MULTIPLY_ADD CROSS_PRODUCT PROJECT REFLECT REFRACT FACEFORWARD "
             "DOT_PRODUCT DISTANCE LENGTH SCALE NORMALIZE ABSOLUTE POWER SIGN MINIMUM MAXIMUM FLOOR CEIL "
             "FRACTION MODULO WRAP SNAP SINE COSINE TANGENT").split()
VMATH_UNARY = {"LENGTH", "NORMALIZE", "ABSOLUTE", "SIGN", "FLOOR", "CEIL", "FRACTION", "SINE", "COSINE",
               "TANGENT", "SCALE"}
BLEND_TYPES = ("MIX DARKEN MULTIPLY BURN LIGHTEN SCREEN DODGE ADD OVERLAY SOFT_LIGHT LINEAR_LIGHT "
               "DIFFERENCE EXCLUSION SUBTRACT DIVIDE HUE SATURATION COLOR VALUE").split()
DIMS = ("1D", "2D", "3D", "4D")
LIGHT_PATH = ("Is Camera Ray", "Is Shadow Ray", "Is Diffuse Ray", "Is Glossy Ray", "Is Singular Ray",
              "Is Reflection Ray", "Is Transmission Ray", "Ray Length", "Ray Depth", "Diffuse Depth",
              "Glossy Depth", "Transparent Depth", "Transmission Depth")


def _principled_inputs(profile):
    if profile == "3.6":
        return [("Base Color", C, (0.8, 0.8, 0.8, 1.0)), ("Subsurface", F, 0.0),
                ("Subsurface Radius", V, (1.0, 0.2, 0.1)), ("Subsurface Color", C, (0.8, 0.8, 0.8, 1.0)),
                ("Subsurface IOR", F, 1.4), ("Subsurface Anisotropy", F, 0.0), ("Metallic", F, 0.0),
                ("Specular", F, 0.5), ("Specular Tint", F, 0.0), ("Roughness", F, 0.5),
                ("Anisotropic", F, 0.0), ("Anisotropic Rotation", F, 0.0), ("Sheen", F, 0.0),
                ("Sheen Tint", F, 0.5), ("Clearcoat", F, 0.0), ("Clearcoat Roughness", F, 0.03),
                ("IOR", F, 1.45), ("Transmission", F, 0.0), ("Transmission Roughness", F, 0.0),
                ("Emission", C, (0.0, 0.0, 0.0, 1.0)), ("Emission Strength", F, 1.0), ("Alpha", F, 1.0),
                ("Normal", V, ZERO3), ("Clearcoat Normal", V, ZERO3), ("Tangent", V, ZERO3)]
    extra = [("Diffuse Roughness", F, 0.0)] if profile == "5.x" else []
    return ([("Base Color", C, (0.8, 0.8, 0.8, 1.0)), ("Metallic", F, 0.0), ("Roughness", F, 0.5),
             ("IOR", F, 1.5), ("Alpha", F, 1.0), ("Normal", V, ZERO3)] + extra +
            [("Subsurface Weight", F, 0.0), ("Subsurface Radius", V, (1.0, 0.2, 0.1)),
             ("Subsurface Scale", F, 0.05), ("Subsurface IOR", F, 1.4), ("Subsurface Anisotropy", F, 0.0),
             ("Specular IOR Level", F, 0.5), ("Specular Tint", C, (1.0, 1.0, 1.0, 1.0)),
             ("Anisotropic", F, 0.0), ("Anisotropic Rotation", F, 0.0), ("Tangent", V, ZERO3),
             ("Transmission Weight", F, 0.0), ("Coat Weight", F, 0.0), ("Coat Roughness", F, 0.03),
             ("Coat IOR", F, 1.5), ("Coat Tint", C, (1.0, 1.0, 1.0, 1.0)), ("Coat Normal", V, ZERO3),
             ("Sheen Weight", F, 0.0), ("Sheen Roughness", F, 0.5), ("Sheen Tint", C, (1.0, 1.0, 1.0, 1.0)),
             ("Emission Color", C, (1.0, 1.0, 1.0, 1.0)), ("Emission Strength", F, 0.0),
             ("Thin Film Thickness", F, 0.0), ("Thin Film IOR", F, 1.33)])


# ------------------------------------------------------ availability updates
def _math_update(node):
    op = node.operation
    node.inputs[1].enabled = op not in MATH_UNARY
    node.inputs[2].enabled = op in MATH_TERNARY


def _vmath_update(node):
    op = node.operation
    node.inputs[1].enabled = op not in VMATH_UNARY
    node.inputs[2].enabled = op in ("MULTIPLY_ADD", "WRAP", "FACEFORWARD")
    node.inputs[3].enabled = op in ("SCALE", "REFRACT")
    scalar = op in ("DOT_PRODUCT", "DISTANCE", "LENGTH")
    node.outputs[0].enabled, node.outputs[1].enabled = not scalar, scalar


def _map_range_update(node):
    flt = node.data_type == "FLOAT"
    stepped = node.interpolation_type == "STEPPED"
    for sock in node.inputs:
        vector = sock.type == V
        sock.enabled = (not vector) == flt and (sock.name != "Steps" or stepped)
    node.outputs[0].enabled, node.outputs[1].enabled = flt, not flt


def _mix_update(node):
    kind = {"FLOAT": "Float", "VECTOR": "Vector", "RGBA": "Color", "ROTATION": "Rotation"}[node.data_type]
    non_uniform = node.data_type == "VECTOR" and node.factor_mode == "NON_UNIFORM"
    for sock in node.inputs:
        if sock.name == "Factor":
            sock.enabled = sock.identifier == ("Factor_Vector" if non_uniform else "Factor_Float")
        else:
            sock.enabled = sock.identifier.endswith("_" + kind)
    for sock in node.outputs:
        sock.enabled = sock.identifier == "Result_" + kind


def _dims_update(node, attr):
    dims = getattr(node, attr)
    for sock in node.inputs:
        if sock.name == "W":
            sock.enabled = dims in ("1D", "4D")
        elif sock.name == "Vector":
            sock.enabled = dims != "1D"


def _noise_update(node):
    _dims_update(node, "noise_dimensions")
    kind = getattr(node, "noise_type", "FBM")
    for sock in node.inputs:
        if sock.name == "Offset":
            sock.enabled = kind in ("RIDGED_MULTIFRACTAL", "HYBRID_MULTIFRACTAL", "HETERO_TERRAIN")
        elif sock.name == "Gain":
            sock.enabled = kind in ("RIDGED_MULTIFRACTAL", "HYBRID_MULTIFRACTAL")


def _voronoi_update(node):
    _dims_update(node, "voronoi_dimensions")
    feature = node.feature
    for sock in node.inputs:
        if sock.name == "Smoothness":
            sock.enabled = feature == "SMOOTH_F1"
        elif sock.name == "Exponent":
            sock.enabled = node.distance == "MINKOWSKI" and node.voronoi_dimensions != "1D"
        elif sock.name in ("Detail", "Roughness", "Lacunarity"):
            sock.enabled = feature != "N_SPHERE_RADIUS"
    for sock in node.outputs:
        if sock.name == "Distance":
            sock.enabled = feature != "N_SPHERE_RADIUS"
        elif sock.name in ("Color", "Position"):
            sock.enabled = feature in ("F1", "F2", "SMOOTH_F1")
        elif sock.name == "W":
            sock.enabled = feature in ("F1", "F2", "SMOOTH_F1") and node.voronoi_dimensions in ("1D", "4D")
        elif sock.name == "Radius":
            sock.enabled = feature == "N_SPHERE_RADIUS"


def _white_update(node):
    _dims_update(node, "noise_dimensions")


def node_specs(profile):
    """bl_idname -> (inputs, outputs, props, update). Socket: (name, identifier, type, default)."""
    legacy, five = profile == "3.6", profile == "5.x"

    def sk(items):
        return [(n, n, t, d) for n, t, d in items]

    mix_in = [("Factor", "Factor_Float", F, 0.5), ("Factor", "Factor_Vector", V, (0.5,) * 3),
              ("A", "A_Float", F, 0.0), ("B", "B_Float", F, 0.0), ("A", "A_Vector", V, ZERO3),
              ("B", "B_Vector", V, ZERO3), ("A", "A_Color", C, (0.5, 0.5, 0.5, 1.0)),
              ("B", "B_Color", C, (0.5, 0.5, 0.5, 1.0))]
    mix_out = [("Result", "Result_Float", F), ("Result", "Result_Vector", V), ("Result", "Result_Color", C)]
    mix_types = ("FLOAT", "VECTOR", "RGBA")
    if not legacy:
        mix_in += [("A", "A_Rotation", V, ZERO3), ("B", "B_Rotation", V, ZERO3)]
        mix_out += [("Result", "Result_Rotation", V)]
        mix_types += ("ROTATION",)
    noise_in = [("Vector", V, ZERO3), ("W", F, 0.0), ("Scale", F, 5.0), ("Detail", F, 2.0),
                ("Roughness", F, 0.5)]
    noise_in += [("Distortion", F, 0.0)] if legacy else [("Lacunarity", F, 2.0), ("Offset", F, 0.0),
                                                          ("Gain", F, 1.0), ("Distortion", F, 0.0)]
    noise_props = {"noise_dimensions": (DIMS, "3D")}
    if not legacy:
        noise_props.update(noise_type=(("MULTIFRACTAL", "RIDGED_MULTIFRACTAL", "HYBRID_MULTIFRACTAL",
                                        "FBM", "HETERO_TERRAIN"), "FBM"), normalize=(bool, True))
    vor_in = [("Vector", V, ZERO3), ("W", F, 0.0), ("Scale", F, 5.0)]
    if not legacy:
        vor_in += [("Detail", F, 0.0), ("Roughness", F, 0.5), ("Lacunarity", F, 2.0)]
    vor_in += [("Smoothness", F, 1.0), ("Exponent", F, 0.5), ("Randomness", F, 1.0)]
    vor_props = {"voronoi_dimensions": (DIMS, "3D"),
                 "feature": (("F1", "F2", "SMOOTH_F1", "DISTANCE_TO_EDGE", "N_SPHERE_RADIUS"), "F1"),
                 "distance": (("EUCLIDEAN", "MANHATTAN", "CHEBYCHEV", "MINKOWSKI"), "EUCLIDEAN")}
    if not legacy:
        vor_props["normalize"] = (bool, False)
    glossy_in = [("Color", C, (0.8, 0.8, 0.8, 1.0)), ("Roughness", F, 0.5)]
    glossy_in += [("Normal", V, ZERO3)] if legacy else [("Anisotropy", F, 0.0), ("Rotation", F, 0.0),
                                                        ("Normal", V, ZERO3), ("Tangent", V, ZERO3)]
    glossy_dist = ("BECKMANN", "GGX", "ASHIKHMIN_SHIRLEY", "MULTI_GGX") + (("SHARP",) if legacy else ())
    bump_in = [("Strength", F, 1.0), ("Distance", F, 1.0)] + ([("Filter Width", F, 0.1)] if five else [])
    bump_in += [("Height", F, 1.0), ("Normal", V, ZERO3)]
    out_in = [("Surface", S, None), ("Volume", S, None), ("Displacement", V, ZERO3)]
    out_in += [] if legacy else [("Thickness", F, 0.0)]
    ss = (("BURLEY", "RANDOM_WALK", "RANDOM_WALK_FIXED_RADIUS") if legacy
          else ("BURLEY", "RANDOM_WALK", "RANDOM_WALK_SKIN"))
    return {
        "ShaderNodeMath": ([("Value", "Value", F, 0.5), ("Value", "Value_001", F, 0.5),
                            ("Value", "Value_002", F, 0.5)], [("Value", "Value", F)],
                           {"operation": (MATH_OPS, "ADD"), "use_clamp": (bool, False)}, _math_update),
        "ShaderNodeVectorMath": ([("Vector", "Vector", V, ZERO3), ("Vector", "Vector_001", V, ZERO3),
                                  ("Vector", "Vector_002", V, ZERO3), ("Scale", "Scale", F, 1.0)],
                                 [("Vector", "Vector", V), ("Value", "Value", F)],
                                 {"operation": (VMATH_OPS, "ADD")}, _vmath_update),
        "ShaderNodeMapRange": ([("Value", "Value", F, 1.0), ("From Min", "From Min", F, 0.0),
                                ("From Max", "From Max", F, 1.0), ("To Min", "To Min", F, 0.0),
                                ("To Max", "To Max", F, 1.0), ("Steps", "Steps", F, 4.0),
                                ("Vector", "Vector", V, ZERO3), ("From Min", "From_Min_FLOAT3", V, ZERO3),
                                ("From Max", "From_Max_FLOAT3", V, (1.0,) * 3),
                                ("To Min", "To_Min_FLOAT3", V, ZERO3), ("To Max", "To_Max_FLOAT3", V, (1.0,) * 3),
                                ("Steps", "Steps_FLOAT3", V, (4.0,) * 3)],
                               [("Result", "Result", F), ("Vector", "Vector", V)],
                               {"data_type": (("FLOAT", "FLOAT_VECTOR"), "FLOAT"),
                                "interpolation_type": (("LINEAR", "STEPPED", "SMOOTHSTEP", "SMOOTHERSTEP"), "LINEAR"),
                                "clamp": (bool, True)}, _map_range_update),
        "ShaderNodeMix": (mix_in, mix_out,
                          {"data_type": (mix_types, "FLOAT"), "blend_type": (tuple(BLEND_TYPES), "MIX"),
                           "factor_mode": (("UNIFORM", "NON_UNIFORM"), "UNIFORM"),
                           "clamp_factor": (bool, True), "clamp_result": (bool, False)}, _mix_update),
        "ShaderNodeMapping": (sk([("Vector", V, ZERO3), ("Location", V, ZERO3), ("Rotation", V, ZERO3),
                                  ("Scale", V, (1.0,) * 3)]), [("Vector", "Vector", V)],
                              {"vector_type": (("POINT", "TEXTURE", "VECTOR", "NORMAL"), "POINT")}, None),
        "ShaderNodeSeparateXYZ": (sk([("Vector", V, ZERO3)]),
                                  [("X", "X", F), ("Y", "Y", F), ("Z", "Z", F)], {}, None),
        "ShaderNodeCombineXYZ": (sk([("X", F, 0.0), ("Y", F, 0.0), ("Z", F, 0.0)]),
                                 [("Vector", "Vector", V)], {}, None),
        "ShaderNodeNewGeometry": ([], [(n, n, t) for n, t in (
            ("Position", V), ("Normal", V), ("Tangent", V), ("True Normal", V), ("Incoming", V),
            ("Parametric", V), ("Backfacing", F), ("Pointiness", F), ("Random Per Island", F))], {}, None),
        "ShaderNodeTexNoise": (sk(noise_in), [("Fac", "Fac", F), ("Color", "Color", C)], noise_props,
                               _noise_update),
        "ShaderNodeTexVoronoi": (sk(vor_in), [(n, n, t) for n, t in (
            ("Distance", F), ("Color", C), ("Position", V), ("W", F), ("Radius", F))], vor_props,
            _voronoi_update),
        "ShaderNodeTexWhiteNoise": (sk([("Vector", V, ZERO3), ("W", F, 0.0)]),
                                    [("Value", "Value", F), ("Color", "Color", C)],
                                    {"noise_dimensions": (DIMS, "3D")}, _white_update),
        "ShaderNodeValToRGB": (sk([("Fac", F, 0.5)]), [("Color", "Color", C), ("Alpha", "Alpha", F)], {}, None),
        "ShaderNodeLayerWeight": (sk([("Blend", F, 0.5), ("Normal", V, ZERO3)]),
                                  [("Fresnel", "Fresnel", F), ("Facing", "Facing", F)], {}, None),
        "ShaderNodeBump": (sk(bump_in), [("Normal", "Normal", V)], {"invert": (bool, False)}, None),
        "ShaderNodeBsdfPrincipled": (sk(_principled_inputs(profile)), [("BSDF", "BSDF", S)],
                                     {"distribution": (("GGX", "MULTI_GGX"), "MULTI_GGX"),
                                      "subsurface_method": (ss, "RANDOM_WALK")}, None),
        "ShaderNodeBsdfGlossy": (sk(glossy_in), [("BSDF", "BSDF", S)],
                                 {"distribution": (glossy_dist, "MULTI_GGX" if not legacy else "GGX")}, None),
        "ShaderNodeBsdfTransparent": (sk([("Color", C, (1.0, 1.0, 1.0, 1.0))]), [("BSDF", "BSDF", S)], {}, None),
        "ShaderNodeAddShader": ([("Shader", "Shader", S, None), ("Shader", "Shader_001", S, None)],
                                [("Shader", "Shader", S)], {}, None),
        "ShaderNodeAttribute": ([], [("Color", "Color", C), ("Vector", "Vector", V), ("Fac", "Fac", F),
                                     ("Alpha", "Alpha", F)],
                                {"attribute_type": (("GEOMETRY", "OBJECT", "INSTANCER", "VIEW_LAYER"), "GEOMETRY"),
                                 "attribute_name": (str, "")}, None),
        "ShaderNodeLightPath": ([], [(n, n, F) for n in LIGHT_PATH], {}, None),
        "ShaderNodeCameraData": ([], [("View Vector", "View Vector", V), ("View Z Depth", "View Z Depth", F),
                                      ("View Distance", "View Distance", F)], {}, None),
        "ShaderNodeValue": ([], [("Value", "Value", F)], {}, None),
        "ShaderNodeMixShader": ([("Fac", "Fac", F, 0.5), ("Shader", "Shader", S, None),
                                 ("Shader", "Shader_001", S, None)], [("Shader", "Shader", S)], {}, None),
        "ShaderNodeOutputMaterial": (sk(out_in), [],
                                     {"target": (("ALL", "EEVEE", "CYCLES"), "ALL"),
                                      "is_active_output": (bool, False)}, None),
    }


# ------------------------------------------------------------------- sockets
class Socket:
    def __init__(self, node, name, identifier, kind, default, is_output):
        self.node, self.name, self.identifier, self.type = node, name, identifier, kind
        self.is_output, self.enabled, self.hide, self.links = is_output, True, False, []
        self._default = default

    @property
    def is_linked(self):
        return bool(self.links)

    @property
    def default_value(self):
        if self.type == S or self.is_output and self.type != S and self._default is None:
            raise AttributeError("%r socket %r has no default_value" % (self.type, self.name))
        return self._default

    @default_value.setter
    def default_value(self, value):
        if self.type == S:
            raise AttributeError("shader socket %r has no default_value" % self.name)
        if not self.enabled:
            raise MockError("value set on unavailable socket %r: Blender ignores it" % (self,))
        size = {C: 4, V: 3}.get(self.type)
        if size:
            if isinstance(value, (str, bytes)) or len(value) != size:
                raise ValueError("%s socket %r expects %d floats, got %r" % (self.type, self.name, size, value))
            value = tuple(float(v) for v in value)
        elif self.type == F:
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError("float socket %r got %r" % (self.name, value))
            value = float(value)
        self._default = value

    def __repr__(self):
        return "<Socket %s.%s>" % (self.node.name, self.identifier)


class SocketList(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            for sock in self:
                if sock.name == key:
                    return sock
            raise KeyError("bpy_prop_collection[key]: key %r not found" % key)
        return list.__getitem__(self, key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


# --------------------------------------------------------------------- nodes
class ColorRampElement:
    """A pointer to a slot of the ramp array, like Blender: sorting moves data under it."""

    def __init__(self, ramp, index):
        object.__setattr__(self, "_ramp", ramp)
        object.__setattr__(self, "_index", index)

    def _data(self):
        return self._ramp._data[self._index]

    def __getattr__(self, name):
        if name in ("position", "color", "alpha"):
            data = self._data()
            return data["color"][3] if name == "alpha" else data[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        data = self._data()
        if name == "position":
            data["position"] = min(1.0, max(0.0, float(value)))
            self._ramp._sort()
        elif name == "color":
            if len(value) != 4:
                raise ValueError("color expects 4 floats")
            data["color"] = tuple(float(v) for v in value)
        elif name == "alpha":
            data["color"] = data["color"][:3] + (float(value),)
        else:
            raise AttributeError("ColorRampElement has no attribute %r" % name)


class ColorRampElements:
    def __init__(self, ramp):
        self._ramp = ramp

    def __len__(self):
        return len(self._ramp._data)

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return ColorRampElement(self._ramp, index)

    def __iter__(self):
        return (ColorRampElement(self._ramp, i) for i in range(len(self)))

    def new(self, position):
        if len(self) >= 32:
            raise MockError("a colour ramp holds at most 32 elements")
        data = {"position": float(position), "color": (0.0, 0.0, 0.0, 1.0)}
        self._ramp._data.append(data)
        self._ramp._sort()
        return ColorRampElement(self._ramp, self._ramp._data.index(data))

    def remove(self, element):
        if len(self) <= 1:
            raise MockError("a colour ramp keeps at least one element")
        del self._ramp._data[element._index]


class ColorRamp:
    ENUMS = {"interpolation": ("EASE", "CARDINAL", "LINEAR", "B_SPLINE", "CONSTANT"),
             "color_mode": ("RGB", "HSV", "HSL"), "hue_interpolation": ("NEAR", "FAR", "CW", "CCW")}

    def __init__(self):
        object.__setattr__(self, "_data", [{"position": 0.0, "color": (0.0, 0.0, 0.0, 1.0)},
                                           {"position": 1.0, "color": (1.0, 1.0, 1.0, 1.0)}])
        object.__setattr__(self, "_values", {"interpolation": "LINEAR", "color_mode": "RGB",
                                             "hue_interpolation": "NEAR"})
        object.__setattr__(self, "elements", ColorRampElements(self))

    def _sort(self):
        self._data.sort(key=lambda d: d["position"])

    def __getattr__(self, name):
        values = object.__getattribute__(self, "_values")
        if name in values:
            return values[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name not in self.ENUMS:
            raise AttributeError("ColorRamp has no attribute %r" % name)
        if value not in self.ENUMS[name]:
            raise TypeError("enum %r not found in %r" % (value, self.ENUMS[name]))
        self._values[name] = value


class Node:
    PLAIN = ("label", "location", "width", "hide", "mute", "select", "parent")

    def __init__(self, tree, bl_idname, spec):
        inputs, outputs, props, update = spec
        d = object.__setattr__
        d(self, "id_data", tree)
        d(self, "bl_idname", bl_idname)
        d(self, "_update", update)
        d(self, "_props", {k: default for k, (_, default) in props.items()})
        d(self, "_kinds", {k: allowed for k, (allowed, _) in props.items()})
        d(self, "_name", "")
        d(self, "label", "")
        d(self, "location", (0.0, 0.0))
        d(self, "width", 140.0)
        d(self, "hide", False)
        d(self, "mute", False)
        d(self, "select", False)
        d(self, "parent", None)
        d(self, "inputs", SocketList(Socket(self, n, i, t, dv, False) for n, i, t, dv in inputs))
        d(self, "outputs", SocketList(Socket(self, n, i, t, None, True) for n, i, t in outputs))
        if bl_idname == "ShaderNodeValToRGB":
            d(self, "color_ramp", ColorRamp())
        if bl_idname == "ShaderNodeValue":       # its number lives on the output socket
            self.outputs[0]._default = 0.5
        if update:
            update(self)

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, value):
        object.__setattr__(self, "_name", self.id_data.nodes._unique(str(value), self))

    def __getattr__(self, key):
        props = object.__getattribute__(self, "_props")
        if key in props:
            return props[key]
        raise AttributeError("'%s' object has no attribute '%s'" % (self.bl_idname, key))

    def __setattr__(self, key, value):
        if key == "name":
            object.__setattr__(self, "_name", self.id_data.nodes._unique(str(value), self))
        elif key in self.PLAIN:
            object.__setattr__(self, key, value)
        elif key in self._props:
            allowed = self._kinds[key]
            if allowed in (bool, str):
                if not isinstance(value, allowed):
                    raise TypeError("%s.%s expects %s, got %r" % (self.bl_idname, key, allowed.__name__, value))
            elif value not in allowed:
                raise TypeError('bpy_struct: item.attr = val: enum "%s" not found in %r' % (value, allowed))
            self._props[key] = value
            if self._update:
                self._update(self)
        else:
            raise AttributeError('bpy_struct: attribute "%s" from "%s" is read-only or missing'
                                 % (key, self.bl_idname))

    def __repr__(self):
        return "<Node %s %r>" % (self.bl_idname, self._name)


class Link:
    def __init__(self, from_socket, to_socket):
        self.from_socket, self.to_socket = from_socket, to_socket
        self.from_node, self.to_node = from_socket.node, to_socket.node
        self.is_valid, self.is_muted = True, False


class Nodes:
    DEFAULT_NAMES = {"ShaderNodeBsdfPrincipled": "Principled BSDF", "ShaderNodeOutputMaterial": "Material Output",
                     "ShaderNodeNewGeometry": "Geometry", "ShaderNodeTexNoise": "Noise Texture",
                     "ShaderNodeTexVoronoi": "Voronoi Texture", "ShaderNodeTexWhiteNoise": "White Noise Texture",
                     "ShaderNodeValToRGB": "Color Ramp", "ShaderNodeMapRange": "Map Range",
                     "ShaderNodeVectorMath": "Vector Math", "ShaderNodeSeparateXYZ": "Separate XYZ",
                     "ShaderNodeCombineXYZ": "Combine XYZ", "ShaderNodeLayerWeight": "Layer Weight",
                     "ShaderNodeBsdfGlossy": "Glossy BSDF", "ShaderNodeBsdfTransparent": "Transparent BSDF",
                     "ShaderNodeMixShader": "Mix Shader", "ShaderNodeAddShader": "Add Shader",
                     "ShaderNodeAttribute": "Attribute", "ShaderNodeLightPath": "Light Path",
                     "ShaderNodeCameraData": "Camera Data", "ShaderNodeValue": "Value"}

    def __init__(self, tree):
        self._tree, self._items = tree, []

    def _unique(self, name, node):
        taken = {n._name for n in self._items if n is not node}
        if name not in taken:
            return name
        i = 1
        while "%s.%03d" % (name, i) in taken:
            i += 1
        return "%s.%03d" % (name, i)

    def new(self, type):
        specs = self._tree._specs
        if type not in specs:
            raise RuntimeError("Node type %s undefined (not covered by the mock or not built in)" % type)
        node = Node(self._tree, type, specs[type])
        self._items.append(node)
        node.name = self.DEFAULT_NAMES.get(type, type.replace("ShaderNode", ""))
        return node

    def remove(self, node):
        for link in [l for l in self._tree.links if node in (l.from_node, l.to_node)]:
            self._tree.links.remove(link)
        self._items.remove(node)

    def clear(self):
        for node in list(self._items):
            self.remove(node)

    def get(self, name, default=None):
        for node in self._items:
            if node._name == name:
                return node
        return default

    def __iter__(self):
        return iter(list(self._items))

    def __len__(self):
        return len(self._items)

    def __getitem__(self, key):
        if isinstance(key, str):
            node = self.get(key)
            if node is None:
                raise KeyError(key)
            return node
        return self._items[key]


class Links:
    def __init__(self, tree):
        self._tree, self._items = tree, []

    def new(self, from_socket, to_socket, verify_limits=True):
        for sock, output in ((from_socket, True), (to_socket, False)):
            if not isinstance(sock, Socket):
                raise TypeError("links.new expects sockets, got %r" % (sock,))
            if sock.is_output != output:
                raise MockError("links.new(%r, %r): wrong socket direction" % (from_socket, to_socket))
            if sock.node.id_data is not self._tree or sock.node not in self._tree.nodes._items:
                raise MockError("socket %r is not in this tree" % (sock,))
            if not sock.enabled:
                raise MockError("link to unavailable socket %r: Blender keeps it but ignores it" % (sock,))
        if (from_socket.type == S) != (to_socket.type == S):
            raise MockError("invalid link %r -> %r (shader vs data)" % (from_socket, to_socket))
        for old in list(to_socket.links):
            self.remove(old)
        link = Link(from_socket, to_socket)
        from_socket.links.append(link)
        to_socket.links.append(link)
        self._items.append(link)
        return link

    def remove(self, link):
        link.from_socket.links.remove(link)
        link.to_socket.links.remove(link)
        self._items.remove(link)

    def clear(self):
        for link in list(self._items):
            self.remove(link)

    def __iter__(self):
        return iter(list(self._items))

    def __len__(self):
        return len(self._items)


class ShaderNodeTree:
    bl_idname = "ShaderNodeTree"

    def __init__(self, profile):
        self._specs = node_specs(profile)
        self.nodes, self.links = Nodes(self), Links(self)

    def _defaults(self):
        bsdf = self.nodes.new("ShaderNodeBsdfPrincipled")
        out = self.nodes.new("ShaderNodeOutputMaterial")
        out.is_active_output = True
        self.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])


# ----------------------------------------------------------------------- IDs
class Material:
    def __init__(self, data, name, profile):
        d = object.__setattr__
        d(self, "_data", data)
        d(self, "_profile", profile)
        d(self, "_removed", False)
        d(self, "_props", {})
        attrs = {"name": name, "diffuse_color": (0.8, 0.8, 0.8, 1.0), "metallic": 0.0, "roughness": 0.4,
                 "use_fake_user": False, "use_backface_culling": False, "pass_index": 0}
        if profile in ("3.6", "4.2"):
            attrs.update(blend_method="OPAQUE", use_nodes=False, node_tree=None)
        else:
            attrs.update(use_nodes=True, node_tree=None)
        if profile != "3.6":
            attrs["surface_render_method"] = "DITHERED"
        d(self, "_attrs", attrs)
        if profile == "5.x":
            attrs["node_tree"] = ShaderNodeTree(profile)
            attrs["node_tree"]._defaults()

    library = None
    ENUMS = {"blend_method": ("OPAQUE", "CLIP", "HASHED", "BLEND"),
             "surface_render_method": ("DITHERED", "BLENDED")}

    def _alive(self):
        if object.__getattribute__(self, "_removed"):
            raise ReferenceError("StructRNA of type Material has been removed")

    def __getattr__(self, key):
        self._alive()
        attrs = object.__getattribute__(self, "_attrs")
        if key in attrs:
            return attrs[key]
        raise AttributeError("'Material' object has no attribute '%s'" % key)

    def __setattr__(self, key, value):
        self._alive()
        attrs = self._attrs
        if key not in attrs or key == "node_tree":
            raise AttributeError('bpy_struct: attribute "%s" from "Material" is read-only or missing' % key)
        if key in self.ENUMS and value not in self.ENUMS[key]:
            raise TypeError("enum %r not found in %r" % (value, self.ENUMS[key]))
        if key == "diffuse_color" and len(value) != 4:
            raise ValueError("diffuse_color expects 4 floats")
        if key == "name":
            value = self._data.materials._unique(str(value), self)
        if key == "use_nodes":
            if self._profile == "5.x":
                return                          # deprecated, always on
            if value and attrs["node_tree"] is None:
                attrs["node_tree"] = ShaderNodeTree(self._profile)
                attrs["node_tree"]._defaults()
        attrs[key] = value

    # custom properties
    def __setitem__(self, key, value):
        self._alive()
        ok = (str, int, float) if not isinstance(value, bool) else ()
        if isinstance(value, (list, tuple)):
            if not all(isinstance(v, (int, float)) for v in value):
                raise TypeError("ID property arrays hold numbers only")
            value = list(value)
        elif not isinstance(value, ok):
            raise TypeError("unsupported ID property %r" % (value,))
        self._props[key] = value

    def __getitem__(self, key):
        self._alive()
        return self._props[key]

    def __contains__(self, key):
        return key in self._props

    def get(self, key, default=None):
        self._alive()
        return self._props.get(key, default)

    def keys(self):
        return list(self._props)

    def as_pointer(self):
        self._alive()
        return id(self)

    def __repr__(self):
        return "<Material %r>" % self._attrs.get("name")


class MaterialCollection:
    def __init__(self, data, profile):
        self._data, self._profile, self._items = data, profile, []

    def _unique(self, name, mat):
        taken = {m._attrs["name"] for m in self._items if m is not mat}
        if name not in taken:
            return name
        i = 1
        while "%s.%03d" % (name, i) in taken:
            i += 1
        return "%s.%03d" % (name, i)

    def new(self, name):
        mat = Material(self._data, "", self._profile)
        self._items.append(mat)
        mat._attrs["name"] = self._unique(str(name), mat)
        return mat

    def remove(self, mat):
        self._items.remove(mat)
        object.__setattr__(mat, "_removed", True)

    def get(self, name, default=None):
        for mat in self._items:
            if mat._attrs["name"] == name:
                return mat
        return default

    def __getitem__(self, key):
        mat = self.get(key) if isinstance(key, str) else self._items[key]
        if mat is None:
            raise KeyError(key)
        return mat

    def __iter__(self):
        return iter(list(self._items))

    def __len__(self):
        return len(self._items)

    def __contains__(self, name):
        return self.get(name) is not None


class ReadOnlyCollection(list):
    def new(self, *args, **kwargs):
        raise MockError("unit 07 must not create %s" % self.kind)

    def load(self, *args, **kwargs):
        raise MockError("unit 07 must not load files into %s" % self.kind)


class BlendData:
    def __init__(self, profile):
        self.materials = MaterialCollection(self, profile)
        self.images = ReadOnlyCollection()
        self.images.kind = "images"
        self.node_groups = ReadOnlyCollection()
        self.node_groups.kind = "node groups"

    def __getattr__(self, key):
        raise MockError("unit 07 accessed bpy.data.%s" % key)


class Types:
    Material = Material
    ShaderNodeTree = ShaderNodeTree
    Node = Node
    NodeSocket = Socket


class Bpy:
    """bpy replacement passed to make_materials(bpy, spec)."""

    def __init__(self, profile="4.2"):
        if profile not in PROFILES:
            raise ValueError(profile)
        object.__setattr__(self, "profile", profile)
        object.__setattr__(self, "data", BlendData(profile))
        object.__setattr__(self, "types", Types)

    def __getattr__(self, key):
        raise MockError("unit 07 accessed bpy.%s" % key)

    def __setattr__(self, key, value):
        raise MockError("unit 07 assigned bpy.%s" % key)
