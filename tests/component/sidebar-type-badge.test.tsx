import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { TypeChip } from '@/components/ui/controls'
import { typeChipColor } from '@/components/prompts/type-colors'

/**
 * The settings panel's I/O type badges sit inside the shell and chat
 * audits. A prompt row draws the kit's type chip: the type's colour is data that
 * tints the chip and marks it with a dot, while the label keeps the design's own ink, so it
 * reads at WCAG AA on every surface (white on the orange image-input fill was 2.7:1). The
 * capitalised type colours must still reach the chip unchanged.
 */
describe('the settings panel type badge', () => {
  it.each(['T2I', 'I2V', 'IT2V', 'IT2I', 'V2T', 'A2T'])('renders %s tinted by its colour, in the design ink', (type) => {
    render(<TypeChip type={type} />)
    const badge = screen.getByText(type)
    expect(badge).toHaveClass('kit-type-chip')
    expect(badge.style.getPropertyValue('--badge-tint')).toBe(typeChipColor(type))
    // No inline ink: the label's colour is the design token the stylesheet gives it.
    expect(badge.style.color).toBe('')
    expect(badge.querySelector('.kit-type-dot')).not.toBeNull()
  })
})
