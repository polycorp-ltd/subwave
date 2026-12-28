// Installed defaults are copies in the station's state dir, so a changed bundled
// asset (say one replaced for licensing) has to be copied over them again.
import { readFile } from 'node:fs/promises';

/** True when a bundled file exists and the installed copy differs from it. */
export async function isStale(installed: string, bundled: string): Promise<boolean> {
  try {
    const [a, b] = await Promise.all([readFile(installed), readFile(bundled)]);
    return !a.equals(b);
  } catch {
    return false;
  }
}
