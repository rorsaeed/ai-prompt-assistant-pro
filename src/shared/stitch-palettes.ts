/**
 * The palettes of the Stitch skin: the ten colour schemes the Flutter
 * build shipped, kept to the fields the
 * Stitch resolver reads.
 *
 * Shared, not renderer-only, because MAIN paints the window's first frame in
 * the resolved `--surface-app` (`src/main/window-background.ts`), and in Stitch
 * that is each palette's Mica base.
 */

export interface StitchModePalette {
  readonly surface: string
  readonly surfaceContainer: string
  readonly sidebar: string
  readonly border: string
  readonly textPrimary: string
  readonly textSecondary: string
  readonly textHint: string
  readonly error: string
  /** The Mica gradient's two stops, top-start to bottom-end. */
  readonly micaBase: string
  readonly micaEnd: string
}

export interface StitchPalette {
  readonly id: StitchPaletteId
  readonly primary: string
  readonly deep: string
  /** The accent the old dark scheme used as its primary. */
  readonly light: string
  readonly pale: string
  readonly success: string
  /** The translucent card overlay's opacity. */
  readonly cardOpacity: number
  readonly lightMode: StitchModePalette
  readonly darkMode: StitchModePalette
}

export const STITCH_PALETTE_IDS = [
  'stitch',
  'ocean',
  'forest',
  'sunset',
  'rose',
  'slate',
  'corporate',
  'high_contrast_light',
  'amoled',
  'winui3'
] as const

export type StitchPaletteId = (typeof STITCH_PALETTE_IDS)[number]

const ERROR_LIGHT = '#dc2626'
const ERROR_DARK = '#f87171'

export const STITCH_PALETTES: Readonly<Record<StitchPaletteId, StitchPalette>> = {
  stitch: {
    id: 'stitch',
    primary: '#7c3aed',
    deep: '#6d28d9',
    light: '#a78bfa',
    pale: '#ede9fe',
    success: '#22c55e',
    cardOpacity: 0.72,
    lightMode: {
      surface: '#fafafc',
      surfaceContainer: '#f4f2f7',
      sidebar: '#f8f6fc',
      border: '#e2e0e8',
      textPrimary: '#1c1b1f',
      textSecondary: '#605d66',
      textHint: '#938f99',
      error: ERROR_LIGHT,
      micaBase: '#f8f6fc',
      micaEnd: '#f0eef5'
    },
    darkMode: {
      surface: '#1c1b2e',
      surfaceContainer: '#252438',
      sidebar: '#201f33',
      border: '#3d3b50',
      textPrimary: '#e6e1e5',
      textSecondary: '#cac4d0',
      textHint: '#938f99',
      error: ERROR_DARK,
      micaBase: '#1c1b2e',
      micaEnd: '#22213a'
    }
  },
  ocean: {
    id: 'ocean',
    primary: '#2563eb',
    deep: '#1d4ed8',
    light: '#60a5fa',
    pale: '#dbeafe',
    success: '#22c55e',
    cardOpacity: 0.72,
    lightMode: {
      surface: '#fafbfd',
      surfaceContainer: '#f0f4fa',
      sidebar: '#f5f8fc',
      border: '#d6e0f0',
      textPrimary: '#0f172a',
      textSecondary: '#475569',
      textHint: '#94a3b8',
      error: ERROR_LIGHT,
      micaBase: '#f5f8fc',
      micaEnd: '#edf1f9'
    },
    darkMode: {
      surface: '#0f172a',
      surfaceContainer: '#1e293b',
      sidebar: '#162033',
      border: '#334155',
      textPrimary: '#e2e8f0',
      textSecondary: '#94a3b8',
      textHint: '#64748b',
      error: ERROR_DARK,
      micaBase: '#0f172a',
      micaEnd: '#162033'
    }
  },
  forest: {
    id: 'forest',
    primary: '#059669',
    deep: '#047857',
    light: '#34d399',
    pale: '#d1fae5',
    success: '#22c55e',
    cardOpacity: 0.72,
    lightMode: {
      surface: '#fafdfb',
      surfaceContainer: '#eff8f3',
      sidebar: '#f4fbf7',
      border: '#d1e7dc',
      textPrimary: '#14241c',
      textSecondary: '#4b6358',
      textHint: '#8da398',
      error: ERROR_LIGHT,
      micaBase: '#f4fbf7',
      micaEnd: '#ecf6f0'
    },
    darkMode: {
      surface: '#0d1f17',
      surfaceContainer: '#162b21',
      sidebar: '#12251c',
      border: '#2d4a3c',
      textPrimary: '#e0f0e8',
      textSecondary: '#a3c4b5',
      textHint: '#6b8e7e',
      error: ERROR_DARK,
      micaBase: '#0d1f17',
      micaEnd: '#14291e'
    }
  },
  sunset: {
    id: 'sunset',
    primary: '#ea580c',
    deep: '#c2410c',
    light: '#fb923c',
    pale: '#fff7ed',
    success: '#22c55e',
    cardOpacity: 0.72,
    lightMode: {
      surface: '#fffcfa',
      surfaceContainer: '#fff3ea',
      sidebar: '#fff8f3',
      border: '#ede0d4',
      textPrimary: '#27180e',
      textSecondary: '#6b5744',
      textHint: '#a0917f',
      error: ERROR_LIGHT,
      micaBase: '#fff8f3',
      micaEnd: '#f8f0e8'
    },
    darkMode: {
      surface: '#1f150d',
      surfaceContainer: '#2d2018',
      sidebar: '#261b12',
      border: '#4d3c2c',
      textPrimary: '#f5e6d8',
      textSecondary: '#c9b5a0',
      textHint: '#8d7a66',
      error: ERROR_DARK,
      micaBase: '#1f150d',
      micaEnd: '#281d14'
    }
  },
  rose: {
    id: 'rose',
    primary: '#e11d48',
    deep: '#be123c',
    light: '#fb7185',
    pale: '#ffe4e6',
    success: '#22c55e',
    cardOpacity: 0.72,
    lightMode: {
      surface: '#fffbfc',
      surfaceContainer: '#fff0f2',
      sidebar: '#fff5f6',
      border: '#f0d4d9',
      textPrimary: '#1f0a10',
      textSecondary: '#6b4450',
      textHint: '#a08890',
      error: ERROR_LIGHT,
      micaBase: '#fff5f6',
      micaEnd: '#f8ecee'
    },
    darkMode: {
      surface: '#1f0d12',
      surfaceContainer: '#2d181e',
      sidebar: '#261218',
      border: '#4d2d36',
      textPrimary: '#f5e0e4',
      textSecondary: '#c9a8b0',
      textHint: '#8d6b75',
      error: ERROR_DARK,
      micaBase: '#1f0d12',
      micaEnd: '#28141a'
    }
  },
  slate: {
    id: 'slate',
    primary: '#475569',
    deep: '#334155',
    light: '#94a3b8',
    pale: '#f1f5f9',
    success: '#22c55e',
    cardOpacity: 0.72,
    lightMode: {
      surface: '#fafafb',
      surfaceContainer: '#f1f3f5',
      sidebar: '#f5f6f8',
      border: '#dde1e8',
      textPrimary: '#0f172a',
      textSecondary: '#64748b',
      textHint: '#94a3b8',
      error: ERROR_LIGHT,
      micaBase: '#f5f6f8',
      micaEnd: '#eceef1'
    },
    darkMode: {
      surface: '#0f1218',
      surfaceContainer: '#1a1e26',
      sidebar: '#15191f',
      border: '#333b48',
      textPrimary: '#e2e8f0',
      textSecondary: '#94a3b8',
      textHint: '#64748b',
      error: ERROR_DARK,
      micaBase: '#0f1218',
      micaEnd: '#171b22'
    }
  },
  corporate: {
    id: 'corporate',
    primary: '#1e40af',
    deep: '#1e3a8a',
    light: '#3b82f6',
    pale: '#eff6ff',
    success: '#059669',
    cardOpacity: 0.72,
    lightMode: {
      surface: '#fcfcfd',
      surfaceContainer: '#f3f5f9',
      sidebar: '#f7f8fb',
      border: '#d4dae5',
      textPrimary: '#111827',
      textSecondary: '#4b5563',
      textHint: '#9ca3af',
      error: ERROR_LIGHT,
      micaBase: '#f7f8fb',
      micaEnd: '#eef1f6'
    },
    darkMode: {
      surface: '#111827',
      surfaceContainer: '#1f2937',
      sidebar: '#172033',
      border: '#374151',
      textPrimary: '#f9fafb',
      textSecondary: '#d1d5db',
      textHint: '#6b7280',
      error: ERROR_DARK,
      micaBase: '#111827',
      micaEnd: '#19202f'
    }
  },
  high_contrast_light: {
    id: 'high_contrast_light',
    primary: '#0000cc',
    deep: '#000099',
    light: '#4444ff',
    pale: '#e0e0ff',
    success: '#008800',
    cardOpacity: 0.72,
    lightMode: {
      surface: '#ffffff',
      surfaceContainer: '#f0f0f0',
      sidebar: '#f5f5f5',
      border: '#888888',
      textPrimary: '#000000',
      textSecondary: '#222222',
      textHint: '#555555',
      error: ERROR_LIGHT,
      micaBase: '#f5f5f5',
      micaEnd: '#ececec'
    },
    darkMode: {
      surface: '#000000',
      surfaceContainer: '#1a1a1a',
      sidebar: '#0d0d0d',
      border: '#666666',
      textPrimary: '#ffffff',
      textSecondary: '#dddddd',
      textHint: '#aaaaaa',
      error: ERROR_DARK,
      micaBase: '#000000',
      micaEnd: '#111111'
    }
  },
  amoled: {
    id: 'amoled',
    primary: '#7c3aed',
    deep: '#6d28d9',
    light: '#a78bfa',
    pale: '#ede9fe',
    success: '#22c55e',
    cardOpacity: 0.72,
    lightMode: {
      surface: '#fafafc',
      surfaceContainer: '#f4f2f7',
      sidebar: '#f8f6fc',
      border: '#e2e0e8',
      textPrimary: '#1c1b1f',
      textSecondary: '#605d66',
      textHint: '#938f99',
      error: ERROR_LIGHT,
      micaBase: '#f8f6fc',
      micaEnd: '#f0eef5'
    },
    darkMode: {
      surface: '#000000',
      surfaceContainer: '#0d0d14',
      sidebar: '#000000',
      border: '#2a2a3a',
      textPrimary: '#eeeef6',
      textSecondary: '#b0b0c0',
      textHint: '#707080',
      error: ERROR_DARK,
      micaBase: '#000000',
      micaEnd: '#080810'
    }
  },
  winui3: {
    id: 'winui3',
    primary: '#0078d4',
    deep: '#005a9e',
    light: '#60cdff',
    pale: '#d6ecff',
    success: '#0f7b0f',
    cardOpacity: 0.78,
    lightMode: {
      surface: '#f3f3f3',
      surfaceContainer: '#ffffff',
      sidebar: '#f9f9f9',
      border: '#e0e0e0',
      textPrimary: '#1a1a1a',
      textSecondary: '#5d5d5d',
      textHint: '#9e9e9e',
      error: '#c42b1c',
      micaBase: '#f9f9f9',
      micaEnd: '#efeff0'
    },
    darkMode: {
      surface: '#202020',
      surfaceContainer: '#2d2d2d',
      sidebar: '#1c1c1c',
      border: '#3d3d3d',
      textPrimary: '#ffffff',
      textSecondary: '#c5c5c5',
      textHint: '#8a8a8a',
      error: '#ff99a4',
      micaBase: '#202020',
      micaEnd: '#282828'
    }
  }
}

/**
 * The palette a `theme_name` wears in Stitch. `signature` — each design's own
 * colours — is Stitch Purple, the Flutter build's default; anything unknown
 * reads as `signature`.
 */
export function stitchPaletteFor(themeName: string): StitchPalette {
  return isStitchPaletteId(themeName) ? STITCH_PALETTES[themeName] : STITCH_PALETTES.stitch
}

function isStitchPaletteId(value: string): value is StitchPaletteId {
  return (STITCH_PALETTE_IDS as readonly string[]).includes(value)
}

/** The palette's colours for one mode. */
export function stitchModePalette(palette: StitchPalette, mode: 'light' | 'dark'): StitchModePalette {
  return mode === 'dark' ? palette.darkMode : palette.lightMode
}
