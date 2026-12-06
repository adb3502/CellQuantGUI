// Test helper: props a test can change after mounting (runes only work in .svelte(.ts) modules).
export function reactive<T extends object>(initial: T): T {
	const props = $state(initial);
	return props;
}
