/** The experiment's display name: the last folder of its path (Windows or POSIX separators). */
export function projectName(path: string | null | undefined): string | null {
	if (!path) return null;
	return path.split(/[\\/]+/).filter(Boolean).pop() ?? null;
}
