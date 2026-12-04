/**
 * Quality flags of the results table. A flag tags a cell that needs a second
 * look: true for the outlier, saturation and dim flags; false for has_nucleus
 * (no nucleus found: its nucleus / cytoplasm values are empty).
 */
export function isFlagColumn(col: string): boolean {
	return col.startsWith('is_outlier_') || col === 'is_saturated' || col === 'is_dim' || col === 'has_nucleus';
}

export function isFlagged(col: string, value: unknown): boolean {
	return col === 'has_nucleus' ? value === false : value === true;
}

/** The columns that flag a row (the low-confidence background tags rows but has no column style). */
export function flagColumnsOf(columns: string[]): string[] {
	return columns.filter((c) => isFlagColumn(c) || c === 'low_confidence_background');
}
