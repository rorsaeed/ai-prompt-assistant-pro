import { existsSync } from 'node:fs'
import { join } from 'node:path'

/**
 * Which llama.cpp build suits this computer, with no shell and no program run: the graphics drivers' own
 * files in `System32`.
 *
 * - `nvcuda.dll` is NVIDIA's CUDA driver library, installed with every NVIDIA display driver that can run CUDA.
 * - `vulkan-1.dll` is the Vulkan loader every Vulkan-capable driver (NVIDIA, AMD, Intel) installs.
 * - Neither: the CPU build.
 *
 * It only picks the default; the user can choose another backend.
 */
export interface DetectBackendOptions {
  readonly platform?: NodeJS.Platform
  /** `SystemRoot`, `windir` … are read from here. */
  readonly env?: NodeJS.ProcessEnv
  readonly exists?: (path: string) => boolean
}

export const NVIDIA_CUDA_DRIVER_DLL = 'nvcuda.dll'
export const VULKAN_LOADER_DLL = 'vulkan-1.dll'

export function detectGraphicsBackend(options: DetectBackendOptions = {}): 'cuda' | 'vulkan' | 'cpu' {
  const platform = options.platform ?? process.platform
  if (platform !== 'win32') return 'cpu'
  const env = options.env ?? process.env
  const exists = options.exists ?? ((path: string): boolean => existsSync(path))
  const root = env['SystemRoot'] ?? env['SYSTEMROOT'] ?? env['windir'] ?? 'C:\\Windows'
  const system32 = join(root, 'System32')
  try {
    if (exists(join(system32, NVIDIA_CUDA_DRIVER_DLL))) return 'cuda'
    if (exists(join(system32, VULKAN_LOADER_DLL))) return 'vulkan'
  } catch {
    // An unreadable folder offers nothing.
  }
  return 'cpu'
}
