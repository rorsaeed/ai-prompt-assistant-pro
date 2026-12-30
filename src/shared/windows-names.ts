/**
 * A name Windows opens as a device and not as a file, whatever ending it has (`CON`, `nul.txt`, `COM1.gguf`). Windows 11
 * no longer does for most of them; Windows 10 does.
 */
export const WINDOWS_DEVICE_NAME = /^(?:con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³]|conin\$|conout\$|clock\$)(?:\..*)?$/iu
