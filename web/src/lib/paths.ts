// Example paths for placeholders. The server only listens on this machine, so the browser's
// system is the one whose folders the user types in.

const windows = typeof navigator !== 'undefined' && /Windows/i.test(navigator.userAgent)

/** "models", "loras" -> models\loras on Windows, models/loras elsewhere. */
export const joinPath = (...parts: string[]) => parts.join(windows ? '\\' : '/')

/** An absolute example: under D:\ on Windows, under the home folder elsewhere. */
export const examplePath = (...parts: string[]) => (windows ? 'D:\\' : '~/') + joinPath(...parts)
