import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { Navigate, useLocation, useNavigate, useParams } from 'react-router-dom'
import { RippleButton } from '../Ripple'
import { SearchIcon, SearchOffIcon } from '../icons'
import { TextField } from '../ui/controls'
import { EmptyState } from '../ui/feedback'
import {
  groupSettingsByHeading,
  groupSettingsBySection,
  resolveSettingsSection,
  searchSettings,
  settingsInSection,
  settingsRoute,
  settingsSection,
  visibleSettingsSections,
  type SettingDef,
  type SettingsSectionId
} from './settings-registry'
import './settings-page.css'

/**
 * The Settings page: one page at `/settings/<section>` that gathers the app's
 * settings, while every control also stays where it was. It is a route, not a tenth tab: the
 * navigation selects no tab while it is open, and the shell runs no tab's behaviour on it.
 *
 * The frame is a vertical list of the sections that have rows (the registry decides), a
 * search across every row above it, and the selected section's rows under their group
 * headings. One page in every design: kit parts, contract tokens and logical properties only.
 */
export function SettingsPage(): React.JSX.Element {
  const { section: requested } = useParams<{ section?: string }>()
  const navigate = useNavigate()
  const location = useLocation()
  const sections = visibleSettingsSections()
  const current = resolveSettingsSection(requested)
  // The search belongs to the visit it was typed in: any navigation (a section picked here, or a
  // deep link from the palette or another control while the page stays mounted) clears it, so the
  // section the address names is the one shown.
  const [search, setSearch] = useState({ visit: location.key, text: '' })
  const query = search.visit === location.key ? search.text : ''
  const setQuery = (text: string): void => setSearch({ visit: location.key, text })
  const listRef = useRef<HTMLDivElement>(null)
  const scrollRef = useRef<HTMLDivElement>(null)
  const baseId = useId()
  const tabId = (id: SettingsSectionId): string => `${baseId}-tab-${id}`
  const panelId = `${baseId}-panel`

  const results = useMemo(() => searchSettings(query), [query])
  const searching = query.trim().length > 0

  // A section opens at its top, as a new page would.
  useEffect(() => {
    if (scrollRef.current !== null) scrollRef.current.scrollTop = 0
  }, [current, searching])

  // `/settings`, an unknown id or a section with no rows yet: the first visible section.
  if (requested !== current) return <Navigate to={settingsRoute(current)} replace />

  const select = (id: SettingsSectionId): void => {
    setQuery('')
    if (id !== current) void navigate(settingsRoute(id))
  }

  /** Up and Down move between the sections, wrapping; Home and End go to either end. */
  const onArrow = (event: KeyboardEvent<HTMLButtonElement>, index: number): void => {
    let next: number | null = null
    if (event.key === 'ArrowDown') next = (index + 1) % sections.length
    else if (event.key === 'ArrowUp') next = (index - 1 + sections.length) % sections.length
    else if (event.key === 'Home') next = 0
    else if (event.key === 'End') next = sections.length - 1
    const target = next === null ? undefined : sections[next]
    if (target === undefined) return
    event.preventDefault()
    select(target.id)
    listRef.current?.querySelector<HTMLElement>(`[data-testid="settings-page-section-${target.id}"]`)?.focus()
  }

  const section = settingsSection(current)

  return (
    <div className="settings-page" data-testid="settings-page">
      <aside className="settings-page-aside">
        <h1 className="settings-page-heading">Settings</h1>
        <TextField
          type="search"
          leading={<SearchIcon size={14} />}
          className="settings-page-search"
          placeholder="Search settings"
          aria-label="Search settings"
          data-testid="settings-page-search"
          dir="auto"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Escape' && query.length > 0) {
              event.preventDefault()
              setQuery('')
            }
          }}
        />
        <div
          ref={listRef}
          role="tablist"
          aria-orientation="vertical"
          aria-label="Settings sections"
          className="settings-page-tabs"
          data-testid="settings-page-sections"
        >
          {sections.map((item, index) => {
            const selected = item.id === current
            const Icon = item.icon
            return (
              <RippleButton
                key={item.id}
                role="tab"
                id={tabId(item.id)}
                aria-selected={selected}
                aria-controls={selected && !searching ? panelId : undefined}
                tabIndex={selected ? 0 : -1}
                data-testid={`settings-page-section-${item.id}`}
                className="settings-page-tab kit-focus"
                onClick={() => select(item.id)}
                onKeyDown={(event) => onArrow(event, index)}
              >
                <Icon size={16} className="settings-page-tab-icon" aria-hidden="true" />
                <span className="settings-page-tab-label">{item.label}</span>
              </RippleButton>
            )
          })}
        </div>
      </aside>

      <div ref={scrollRef} className="settings-page-main">
        <div className="settings-page-content">
          {searching ? (
            <SearchResults query={query} results={results} />
          ) : (
            <section
              role="tabpanel"
              id={panelId}
              aria-labelledby={tabId(current)}
              className="settings-page-panel"
              data-testid="settings-page-panel"
              data-section={current}
            >
              <header className="settings-page-panel-head">
                <h2 className="settings-page-title">{section.label}</h2>
                <p className="settings-page-description">{section.description}</p>
              </header>
              {groupSettingsByHeading(settingsInSection(current)).map((group) => (
                <div key={group.title} className="settings-page-group">
                  <h3 className="settings-page-group-title">{group.title}</h3>
                  <SettingsList rows={group.rows} />
                </div>
              ))}
            </section>
          )}
        </div>
      </div>
    </div>
  )
}

/** Every row a search found, under the section each belongs to; or the empty state. */
function SearchResults({ query, results }: { query: string; results: readonly SettingDef[] }): React.JSX.Element {
  const count = results.length
  return (
    <section aria-label="Search results" className="settings-page-panel" data-testid="settings-page-results">
      <p className="sr-only" role="status">
        {count === 0 ? 'No settings found' : count === 1 ? '1 setting found' : `${count} settings found`}
      </p>
      {count === 0 ? (
        <div data-testid="settings-page-search-empty">
          <EmptyState
            icon={<SearchOffIcon size={28} />}
            title="No settings match"
            subtitle={`Nothing matches “${query.trim()}”.`}
            hint="Try another word, or clear the search to return to the section."
          />
        </div>
      ) : (
        groupSettingsBySection(results).map(({ section, rows }) => {
          const Icon = section.icon
          return (
            <div
              key={section.id}
              className="settings-page-group"
              data-testid={`settings-page-results-${section.id}`}
            >
              <h2 className="settings-page-result-title">
                <Icon size={16} aria-hidden="true" />
                {section.label}
              </h2>
              <SettingsList rows={rows} />
            </div>
          )
        })
      )}
    </section>
  )
}

function SettingsList({ rows }: { rows: readonly SettingDef[] }): React.JSX.Element {
  return (
    <div className="settings-page-list">
      {rows.map((row) => {
        const Row = row.component
        return <Row key={row.id} setting={row} />
      })}
    </div>
  )
}
