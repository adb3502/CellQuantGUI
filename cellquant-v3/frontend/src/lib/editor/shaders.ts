/**
 * GLSL ES 3.00 for the editor canvas. One quad per displayed tile; the
 * fragment shader composites up to six channels (contrast and colour), then
 * the labels (fill, outline, hover, selection, flags, dimming) from a dense
 * index texture and the per-index state texture. Everything is read with
 * `texelFetch`.
 *
 * Each texture comes with a geometry `vec3(originX, originY, scale)`: the
 * level-0 image pixel of its texel (0, 0) and the level-0 pixels per texel
 * (2^level). A tile from a coarser level than the one being drawn is placed
 * by the same rule, which is how missing tiles fall back.
 */

/** Width of the state texture: index i is texel (i % 4096, i / 4096). */
export const STATE_WIDTH = 4096;

export type ChannelKind = 'u16' | 'f32';

export const VERTEX_SHADER = `#version 300 es
in vec2 a_pos;
uniform vec4 u_rect;   // x0, y0, x1, y1 in level-0 image pixels
uniform vec3 u_view;   // cx, cy, zoom
uniform vec2 u_size;   // canvas size, device pixels
out vec2 v_img;
void main() {
  vec2 p = mix(u_rect.xy, u_rect.zw, a_pos);
  v_img = p;
  vec2 s = (p - u_view.xy) * u_view.z + u_size * 0.5;  // screen pixels, y down
  gl_Position = vec4(s.x / u_size.x * 2.0 - 1.0, 1.0 - s.y / u_size.y * 2.0, 0.0, 1.0);
}
`;

function channelBlock(k: number, kind: ChannelKind): string {
	const sampler = kind === 'u16' ? 'usampler2D' : 'sampler2D';
	return `
uniform ${sampler} u_ch${k};
uniform vec3 u_chGeo${k};
uniform vec2 u_chRange${k};
uniform vec3 u_chColor${k};
uniform float u_chOn${k};
vec3 channel${k}() {
  if (u_chOn${k} < 0.5) return vec3(0.0);
  ivec2 c = clamp(ivec2(floor((v_img - u_chGeo${k}.xy) / u_chGeo${k}.z)), ivec2(0), textureSize(u_ch${k}, 0) - 1);
  float v = float(texelFetch(u_ch${k}, c, 0).r);
  float span = max(u_chRange${k}.y - u_chRange${k}.x, 1e-20);
  return clamp((v - u_chRange${k}.x) / span, 0.0, 1.0) * u_chColor${k};
}
`;
}

/** The fragment shader for one combination of visible channel types (at most six). */
export function fragmentShader(kinds: ChannelKind[]): string {
	const blocks = kinds.map((kind, k) => channelBlock(k, kind)).join('');
	const sum = kinds.map((_, k) => `channel${k}()`).join(' + ') || 'vec3(0.0)';
	return `#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
precision highp sampler2D;
in vec2 v_img;
out vec4 o_color;

uniform float u_zoom;        // device pixels per level-0 pixel
uniform highp usampler2D u_labels;
uniform vec3 u_lbGeo;
uniform float u_lbOn;
uniform highp usampler2D u_state;
uniform int u_mode;          // bit 1 fill, bit 2 outline; 0 = masks hidden
uniform float u_fillAlpha;
uniform uint u_hover;        // dense index under the pointer, 0 = none

const uint FLAG_SELECTED = 1u;
const uint FLAG_FLAGGED = 2u;
const uint FLAG_DIMMED = 4u;
const uint FLAG_HIDDEN = 8u;
${blocks}
uint labelAt(ivec2 a) { return texelFetch(u_labels, a, 0).r; }

void main() {
  vec3 rgb = min(${sum}, vec3(1.0));
  if (u_mode != 0 && u_lbOn > 0.5) {
    vec2 t = (v_img - u_lbGeo.xy) / u_lbGeo.z;
    ivec2 size = textureSize(u_labels, 0) - 2;           // without the apron
    ivec2 a = clamp(ivec2(floor(t)), ivec2(0), size - 1) + 1;
    uint idx = labelAt(a);
    uvec4 st = uvec4(0u);
    if (idx != 0u) st = texelFetch(u_state, ivec2(int(idx % ${STATE_WIDTH}u), int(idx / ${STATE_WIDTH}u)), 0);
    if (idx != 0u && (st.a & FLAG_HIDDEN) == 0u) {
      vec3 col = vec3(st.rgb) / 255.0;
      bool selected = (st.a & FLAG_SELECTED) != 0u;
      bool flagged = (st.a & FLAG_FLAGGED) != 0u;
      bool dimmed = (st.a & FLAG_DIMMED) != 0u;
      bool hovered = idx == u_hover;

      float alpha = (u_mode & 1) != 0 ? u_fillAlpha : 0.0;
      if (selected) alpha = max(alpha, 0.45);
      if (hovered) alpha = max(alpha, 0.3);
      if (dimmed) alpha *= 0.3;
      rgb = mix(rgb, col, alpha);

      // Outline: the cell's own pixels within a line width of a boundary with another label.
      bool outline = (u_mode & 2) != 0 || selected || hovered || flagged;
      if (outline) {
        vec2 f = t - floor(t);
        float px = u_lbGeo.z * u_zoom;                     // device pixels per label texel
        float lw = selected ? 2.5 : 1.5;
        bool edge = (labelAt(a - ivec2(1, 0)) != idx && f.x * px < lw)
                 || (labelAt(a + ivec2(1, 0)) != idx && (1.0 - f.x) * px < lw)
                 || (labelAt(a - ivec2(0, 1)) != idx && f.y * px < lw)
                 || (labelAt(a + ivec2(0, 1)) != idx && (1.0 - f.y) * px < lw);
        if (edge) {
          vec3 line = selected ? vec3(1.0) : flagged ? vec3(1.0, 0.45, 0.1) : col;
          if (hovered && !selected) line = mix(line, vec3(1.0), 0.5);
          rgb = dimmed ? mix(rgb, line, 0.35) : line;
        }
      }
    }
  }
  o_color = vec4(rgb, 1.0);
}
`;
}
