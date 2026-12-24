// Instanced rounded rectangles with analytic anti-aliasing. Colors are straight RGBA; the
// output is premultiplied.
struct Globals {
    resolution: vec2<f32>,
    pad: vec2<f32>,
}

struct Rect {
    rect: vec4<f32>,   // x, y, width, height in pixels, top-left origin
    color: vec4<f32>,  // straight RGBA, 0..1
    params: vec4<f32>, // corner radius in pixels, unused
}

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var<storage, read> rects: array<Rect>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) instance: u32,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOutput {
    // Two triangles over the rectangle, grown by 1px for the anti-aliased edge.
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let r = rects[instance].rect;
    let pixel = r.xy - vec2<f32>(1.0) + corners[vertex] * (r.zw + vec2<f32>(2.0));
    let ndc = vec2<f32>(
        pixel.x / globals.resolution.x * 2.0 - 1.0,
        1.0 - pixel.y / globals.resolution.y * 2.0,
    );
    var out: VertexOutput;
    out.position = vec4<f32>(ndc, 0.0, 1.0);
    out.instance = instance;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let item = rects[in.instance];
    let half_size = item.rect.zw * 0.5;
    if (any(half_size <= vec2<f32>(0.0))) {
        discard;
    }
    let radius = clamp(item.params.x, 0.0, min(half_size.x, half_size.y));
    let p = in.position.xy - (item.rect.xy + half_size);
    let q = abs(p) - half_size + vec2<f32>(radius);
    let dist = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
    let alpha = item.color.a * clamp(0.5 - dist, 0.0, 1.0);
    return vec4<f32>(item.color.rgb * alpha, alpha);
}
