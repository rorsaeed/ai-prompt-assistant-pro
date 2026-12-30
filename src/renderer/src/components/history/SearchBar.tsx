import { useEffect, useRef, useState } from 'react'
import { ClearIcon, SearchIcon } from '../icons'
import { IconButton, TextField } from '../ui/controls'

/**
 * The including the 300 ms debounce and the
 * clear button that fires immediately rather than through the debounce.
 *
 * The field is the kit's `TextField` with a leading glyph: 28px in Signal,
 * 32px in Workbench (history.css). It stays `type="search"`, which the history drawer's
 * initial focus looks for.
 */
export function ConversationSearchBar({
  onSearchChanged,
  initialQuery
}: {
  onSearchChanged: (query: string) => void
  initialQuery?: string
}): React.JSX.Element {
  const [value, setValue] = useState(initialQuery ?? '')
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => {
    return () => {
      if (timer.current !== null) clearTimeout(timer.current)
    }
  }, [])

  const handleChange = (next: string): void => {
    setValue(next)
    if (timer.current !== null) clearTimeout(timer.current)
    timer.current = setTimeout(() => onSearchChanged(next), 300)
  }

  const clear = (): void => {
    if (timer.current !== null) clearTimeout(timer.current)
    setValue('')
    onSearchChanged('')
  }

  return (
    <div className="history-search">
      <TextField
        type="search"
        dir="auto"
        aria-label="Search conversations"
        data-testid="history-search"
        placeholder="Search conversations..."
        leading={<SearchIcon />}
        value={value}
        onChange={(event) => handleChange(event.target.value)}
        onKeyDown={(event) => {
          // Escape empties a non-empty search, as the native search field does; an empty one
          // lets the key through to whatever owns it (the history drawer closes on it).
          if (event.key === 'Escape' && value.length > 0) {
            event.preventDefault()
            event.stopPropagation()
            clear()
          }
        }}
      />
      {value.length > 0 ? (
        <IconButton label="Clear search" size="sm" className="history-search-clear" onClick={clear}>
          <ClearIcon />
        </IconButton>
      ) : null}
    </div>
  )
}
