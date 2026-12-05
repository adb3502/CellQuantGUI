/**
 * "Try it with sample images": the person chooses a folder with the usual folder picker, the
 * engine copies the bundled sample experiment into a new sub-folder of it, and Setup opens that
 * copy like any experiment. The sample is public data (see static/art/CREDITS.md).
 */
import { apiErrorMessage, browseFolder, copySampleImages } from '$api/client';
import { showToast } from '$stores/toast';

export async function trySampleImages(open: (path: string) => void): Promise<void> {
	let parent: string | null;
	try {
		parent = await browseFolder({ title: 'Choose where to put the sample images' });
	} catch (e) {
		showToast(`Could not open the folder dialog: ${e instanceof Error ? e.message : String(e)}`);
		return;
	}
	if (!parent) return;
	try {
		const done = await copySampleImages(parent);
		showToast(
			`Copied ${done.files} sample TIFFs (U2OS cells from the Cell Painting Gallery, CC0) to ${done.path}`,
			'info'
		);
		open(done.path);
	} catch (e) {
		showToast(apiErrorMessage(e, 'The sample images could not be copied.'));
	}
}
