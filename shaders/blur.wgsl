// Separable Gaussian blur with clamped edges: run blur_x, then blur_y.
struct BlurParams {
    radius: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: BlurParams;

fn blur(id: vec2<u32>, direction: vec2<i32>) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(src));
    let radius = i32(min(params.radius, 64u));
    let sigma = max(f32(radius) / 3.0, 0.5);
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var i = -radius; i <= radius; i++) {
        let weight = exp(-f32(i * i) / (2.0 * sigma * sigma));
        let coord = clamp(vec2<i32>(id) + direction * i, vec2<i32>(0), size - 1);
        sum += textureLoad(src, coord, 0) * weight;
        total += weight;
    }
    return sum / total;
}

@compute @workgroup_size(8, 8)
fn blur_x(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= textureDimensions(dst))) {
        return;
    }
    textureStore(dst, id.xy, blur(id.xy, vec2<i32>(1, 0)));
}

@compute @workgroup_size(8, 8)
fn blur_y(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= textureDimensions(dst))) {
        return;
    }
    textureStore(dst, id.xy, blur(id.xy, vec2<i32>(0, 1)));
}
