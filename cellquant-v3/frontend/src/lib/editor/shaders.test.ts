import { describe, expect, it } from 'vitest';
import { FLAG_DIMMED, FLAG_FLAGGED, FLAG_HIDDEN, FLAG_SELECTED } from './renderer';
import { fragmentShader } from './shaders';

describe('fragment shader flags', () => {
	const src = fragmentShader(['u16']);

	it('uses the same flag bits as the state texture', () => {
		expect(src).toContain(`FLAG_SELECTED = ${FLAG_SELECTED}u`);
		expect(src).toContain(`FLAG_FLAGGED = ${FLAG_FLAGGED}u`);
		expect(src).toContain(`FLAG_DIMMED = ${FLAG_DIMMED}u`);
		expect(src).toContain(`FLAG_HIDDEN = ${FLAG_HIDDEN}u`);
	});

	it('draws a hidden cell as background: no fill, no outline', () => {
		// The whole label branch (fill and outline) is skipped for a hidden index.
		expect(src).toMatch(/if \(idx != 0u && \(st\.a & FLAG_HIDDEN\) == 0u\) \{[\s\S]*bool outline/);
	});
});
