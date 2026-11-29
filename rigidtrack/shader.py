import bpy
from numbers import Number

from tqdm import tqdm

def make_value_shader_node(value: Number, node_tree: bpy.types.NodeTree, name: str = None, location: tuple[float, float] = None) -> bpy.types.NodeSocket:
    value_node = node_tree.nodes.new("ShaderNodeValue")
    value_node.outputs[0].default_value = value
    if name is not None:
        value_node.name = name
    if location is not None:
        value_node.location = location
    return value_node.outputs[0]


def trace_shader_alpha(input_socket: bpy.types.NodeSocket, node_tree: bpy.types.ShaderNodeTree, visited_nodes: dict | None = None, group_node_stack=None) -> bpy.types.NodeSocket:
    """Recursively simulate the alpha contribution from the shader tree"""
    nodes, links = node_tree.nodes, node_tree.links
    
    if not input_socket.is_linked:
        # Socket is not linked, return its default value if exists, otherwise return 1.0 (opaque)
        return make_value_shader_node(getattr(input_socket, 'default_value', 1.0), node_tree, "polytrack:alpha@Default", (input_socket.node.location.x, input_socket.node.location.y - 1000))
    
    # Trace back to the connected node
    node = input_socket.links[0].from_node

    # If we've already visited this node, return the cached output socket
    if visited_nodes is None:
        visited_nodes = {}

    if node in visited_nodes:
        if visited_nodes[node] is None:
            # visited but not yet resolved means we are in a recursion, return default alpha=1.0 to avoid infinite loop
            print(f"Recursion detected in alpha trace {node_tree.original.name} at node {node.name}. Returning default alpha=1.0")
            visited_nodes[node] = make_value_shader_node(1.0, node_tree, f"polytrack:alpha@{node.name}", (node.location.x, node.location.y - 1000))
            return visited_nodes[node]
        else:
            return visited_nodes[node]
    visited_nodes[node] = None    # Mark as visited but not yet resolved

    # Resolve based on node type
    if node.type == 'MIX_SHADER':
        # Recursively get alpha from Shader1 and Shader2
        alpha1 = trace_shader_alpha(node.inputs[1], node_tree, visited_nodes, group_node_stack)
        alpha2 = trace_shader_alpha(node.inputs[2], node_tree, visited_nodes, group_node_stack)

        mix_rgb = nodes.new("ShaderNodeMixRGB")
        mix_rgb.name = f"polytrack:alpha@{node.name}"
        mix_rgb.blend_type = 'MIX'
        mix_rgb.location = (node.location.x, node.location.y - 1000)

        # Connect original Fac input
        if node.inputs[0].is_linked:
            links.new(node.inputs[0].links[0].from_socket, mix_rgb.inputs[0])
        else:
            mix_rgb.inputs[0].default_value = node.inputs[0].default_value
        
        links.new(alpha1, mix_rgb.inputs[1])
        links.new(alpha2, mix_rgb.inputs[2])

        visited_nodes[node] = mix_rgb.outputs[0]
        
        return mix_rgb.outputs[0]
    
    elif node.type == 'ADD_SHADER':
        # Mix by 0.5
        alpha_1 = trace_shader_alpha(node.inputs[0], node_tree, visited_nodes, group_node_stack)
        alpha_2 = trace_shader_alpha(node.inputs[1], node_tree, visited_nodes, group_node_stack)
        
        mix_node = nodes.new("ShaderNodeMix")
        mix_node.name = f"polytrack:alpha@{node.name}"
        mix_node.data_type = 'FLOAT'
        mix_node.inputs[0].default_value = 0.5
        mix_node.location = (node.location.x, node.location.y - 1000)
        links.new(alpha_1, mix_node.inputs[1])
        links.new(alpha_2, mix_node.inputs[2])

        visited_nodes[node] = mix_node.outputs[0]
        return visited_nodes[node]
    
    elif node.type == 'BSDF_TRANSPARENT': 
        color_input = node.inputs[0]
        if color_input.is_linked:
            invert_node = nodes.new('ShaderNodeInvert')
            invert_node.location = (node.location.x - 150, node.location.y - 1000)
            invert_node.inputs[0].default_value = 1.0
            rgb_to_bw_node = nodes.new('ShaderNodeRGBToBW')
            rgb_to_bw_node.location = (node.location.x + 150, node.location.y - 1000)
            links.new(color_input.links[0].from_socket, invert_node.inputs[1])
            links.new(invert_node.outputs[0], rgb_to_bw_node.inputs[0])

            visited_nodes[node] = rgb_to_bw_node.outputs[0]
            return rgb_to_bw_node.outputs[0]
        else:
            color = color_input.default_value
            alpha = 1 - (0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2])
            visited_nodes[node] = make_value_shader_node(alpha, node_tree, f"polytrack:alpha@{node.name}", (node.location.x, node.location.y - 1000))
            return visited_nodes[node]

    elif node.type == 'BSDF_PRINCIPLED':
        alpha_input = node.inputs[4]
        if alpha_input.is_linked:
            visited_nodes[node] = alpha_input.links[0].from_socket
            return visited_nodes[node]
        else:
            visited_nodes[node] = make_value_shader_node(alpha_input.default_value, node_tree, f"polytrack:alpha@{node.name}", (node.location.x, node.location.y - 1000))
            return visited_nodes[node]

    elif node.type == 'GROUP':
        # Enter a group
        group_output = next((n for n in node.node_tree.nodes if n.type == 'GROUP_OUTPUT'), None)
        if group_output:
            visited_nodes[node] = trace_shader_alpha(group_output.inputs[list(node.outputs).index(input_socket.links[0].from_socket)], node_tree, visited_nodes, (group_node_stack or []) + [node])
            return visited_nodes[node]

    elif node.type == 'GROUP_INPUT':
        # Exit a group
        if len(group_node_stack) > 1:
            visited_nodes[node] = trace_shader_alpha(group_node_stack[-1].inputs[list(node.outputs).index(input_socket.links[0].from_socket)], node_tree, visited_nodes, group_node_stack[:-1])
            return visited_nodes[node]
        else:
            print(f"Group input {node.name} has no parent group")
    
    # Default case: treat as opaque
    visited_nodes[node] = make_value_shader_node(1.0, node_tree, f"polytrack:alpha@{node.name}", (node.location.x, node.location.y - 1000))
    return visited_nodes[node]


def make_rigidtrack_shader_node_group() -> bpy.types.NodeGroup:
    """Create a shader group that outputs (instance_id, face_id, depth)."""
    if 'PolyTrackShaderNodeGroup' in bpy.data.node_groups:
        bpy.data.node_groups.remove(bpy.data.node_groups['PolyTrackShaderNodeGroup'])
    node_group = bpy.data.node_groups.new(name="PolyTrackShaderNodeGroup", type='ShaderNodeTree')
    node_group.interface.new_socket('IDVector', in_out='OUTPUT', socket_type='NodeSocketVector')
    nodes, links = node_group.nodes, node_group.links

    object_info = nodes.new("ShaderNodeObjectInfo")
    object_info.location = (-147, 782)

    attribute = nodes.new("ShaderNodeAttribute")
    attribute.location = (-214, 550)
    attribute.attribute_name = 'poly_id'

    add = nodes.new("ShaderNodeMath")
    add.operation = 'ADD'
    add.location = ( -21, 782)

    camera_data = nodes.new("ShaderNodeCameraData")
    camera_data.name = f"polytrack:camera_data"
    camera_data.location = (-214, 300)

    combine_xyz = nodes.new("ShaderNodeCombineXYZ")
    combine_xyz.name = f"polytrack:combine_xyz"
    combine_xyz.location = (216, 713)

    group_output = nodes.new("NodeGroupOutput")
    group_output.location = (448, 713)

    links.new(object_info.outputs[3], add.inputs[0])            # Object ID -> add
    links.new(object_info.outputs[5], add.inputs[1])            # Random -> add
    links.new(add.outputs[0], combine_xyz.inputs[0])            # X: Random + Object ID
    links.new(attribute.outputs[2], combine_xyz.inputs[1])      # Y: Poly ID
    links.new(camera_data.outputs[1], combine_xyz.inputs[2])    # Z: Depth
    links.new(combine_xyz.outputs[0], group_output.inputs[0])

    return node_group
    

def set_shader_node_tree_rigidtrack(node_tree: bpy.types.ShaderNodeTree, alpha_threshold: float):
    clear_shader_node_tree_rigidtrack(node_tree)
    
    # Simulate alpha from original material
    nodes, links = node_tree.nodes, node_tree.links

    original_output = next((n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if not original_output:
        return
    
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (original_output.location.x + 600, original_output.location.y - 1000)
    output.name = f"polytrack:output@{original_output.name}"

    if original_output.inputs[0].is_linked: 
        # has surface
        alpha_socket = trace_shader_alpha(original_output.inputs[0], node_tree)

        mix_shader = nodes.new("ShaderNodeMixShader")
        mix_shader.name = f"polytrack:mix"
        mix_shader.location = (original_output.location.x + 400, original_output.location.y - 1000)

        transparent = nodes.new("ShaderNodeBsdfTransparent")
        transparent.name = f"polytrack:transparent"
        transparent.location = (original_output.location.x + 200, original_output.location.y - 1200)

        emission = nodes.new("ShaderNodeEmission")
        emission.name = f"polytrack:emission"
        emission.location = (original_output.location.x + 200, original_output.location.y - 1400)

        if 'PolyTrackShaderNodeGroup' not in bpy.data.node_groups:
            polytrack_node_group = make_rigidtrack_shader_node_group()
        polytrack_node_group = bpy.data.node_groups['PolyTrackShaderNodeGroup']
        polytrack_node = nodes.new("ShaderNodeGroup")
        polytrack_node.name = f"polytrack:polytrack_node_group"
        polytrack_node.node_tree = polytrack_node_group
        polytrack_node.location = (original_output.location.x, original_output.location.y - 1400)
        math_greater_than = nodes.new("ShaderNodeMath")
        math_greater_than.name = f"polytrack:greater_than"
        math_greater_than.operation = 'GREATER_THAN'
        math_greater_than.inputs[1].default_value = alpha_threshold
        math_greater_than.location = (original_output.location.x + 200, original_output.location.y - 1000)

        # Build final mix shader structure
        links.new(alpha_socket, math_greater_than.inputs[0])
        links.new(math_greater_than.outputs[0], mix_shader.inputs[0])
        links.new(transparent.outputs[0], mix_shader.inputs[1])
        links.new(polytrack_node.outputs[0], emission.inputs[0])
        links.new(emission.outputs[0], mix_shader.inputs[2])
        links.new(mix_shader.outputs[0], output.inputs[0])
    else:
        # No surface, maybe volume. Set transparent
        transparent = nodes.new("ShaderNodeBsdfTransparent")
        transparent.name = f"polytrack:transparent"
        transparent.location = (original_output.location.x + 200, original_output.location.y - 1200)

        links.new(transparent.outputs[0], output.inputs[0])

    # Set active output 
    nodes.active = output


def clear_shader_node_tree_rigidtrack(node_tree: bpy.types.ShaderNodeTree):
    # Reset active output
    try:
        output = next(n for n in node_tree.nodes if n.name.startswith('polytrack:output'))
        original_output = node_tree.nodes[output.name.replace('polytrack:output@', '')]
        node_tree.nodes.active = original_output
    except StopIteration:
        return

    # Remove nodes
    for node in list(node_tree.nodes):
        if node.name.startswith('polytrack'):
            node_tree.nodes.remove(node)


def ensure_material_nodes():
    default_mat = bpy.data.materials.get("Default_Material")
    if not default_mat:
        default_mat = bpy.data.materials.new(name="Default_Material")
        default_mat.use_nodes = True
    
    for obj in bpy.data.objects:
        if obj.type not in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}:
            continue
        
        if not obj.data.materials:
            obj.data.materials.append(default_mat)
            continue
        
        for i in range(len(obj.data.materials)):
            if obj.data.materials[i] is None:
                obj.data.materials[i] = default_mat
            
            if obj.data.materials[i] and not obj.data.materials[i].use_nodes:
                obj.data.materials[i].use_nodes = True


def set_shader_rigidtrack(alpha_threshold: float = 0.1):
    ensure_material_nodes()
    make_rigidtrack_shader_node_group()
    for mat in tqdm(bpy.data.materials, desc="Setting up material nodes"):
        mat: bpy.types.Material
        mat.use_nodes = True
        set_shader_node_tree_rigidtrack(mat.node_tree, alpha_threshold=alpha_threshold)
    
    for node_tree in tqdm(bpy.data.node_groups, desc="Setting up node groups"):
        if node_tree.type == 'SHADER':
            set_shader_node_tree_rigidtrack(node_tree, alpha_threshold=alpha_threshold)


def clear_shader_rigidtrack():
    for mat in bpy.data.materials:
        mat: bpy.types.Material
        if mat.use_nodes:
            clear_shader_node_tree_rigidtrack(mat.node_tree)
    
    for node_tree in bpy.data.node_groups:
        if node_tree.type == 'SHADER':
            clear_shader_node_tree_rigidtrack(node_tree)