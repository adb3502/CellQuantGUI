import { describe, expect, it } from 'vitest';
import { projectName } from './project';

describe('projectName', () => {
	it('is the last folder of a Windows or POSIX path', () => {
		expect(projectName('C:\\Users\\Saini Lab\\2026-11-28_HeLa\\')).toBe('2026-11-28_HeLa');
		expect(projectName('D:\\data\\run 1')).toBe('run 1');
		expect(projectName('/mnt/data/exp')).toBe('exp');
		expect(projectName(null)).toBeNull();
		expect(projectName('')).toBeNull();
	});
});
