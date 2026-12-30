/**
 * I/O type badge colours. The Dart source uses `Colors.blue.shade700` and
 * friends (
 * prompt_builder_screen.dart:44-49); those are fixed Material palette entries,
 * so the hex values are copied rather than re-derived.
 */
const BLUE_700 = '#1976D2' // design-waiver(colour): an I/O type's hue, data passed to CSS as a tint
const ORANGE_700 = '#F57C00' // design-waiver(colour): an I/O type's hue, data passed to CSS as a tint
const PURPLE_700 = '#7B1FA2' // design-waiver(colour): an I/O type's hue, data passed to CSS as a tint
const GREY_600 = '#757575' // design-waiver(colour): an I/O type's hue, data passed to CSS as a tint

export function typeChipColor(type: string): string {
  if (type.startsWith('V')) return BLUE_700
  if (type.startsWith('I')) return ORANGE_700
  if (type.startsWith('A')) return PURPLE_700
  return GREY_600
}

/** Display order for the I/O type chips; anything unknown is appended. */
export const TYPE_ORDER: readonly string[] = [
  'T2I',
  'T2V',
  'T2T',
  'T2A',
  'I2I',
  'I2V',
  'I2T',
  'IT2I',
  'IT2V',
  'IT2T',
  'V2V',
  'V2I',
  'V2T',
  'VT2V',
  'VT2I',
  'VT2T',
  'A2T'
]
