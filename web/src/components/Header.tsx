import { useCallback, useEffect, useRef, useState } from "react";
import type { IsoDate, StandingsSnapshot } from "../types";
import { formatGeneratedAt, formatPhaseLabel } from "../lib/format";
import { isDateInputInBounds } from "../lib/routing";

export type ActiveTab = "standings" | "games";

const DATE_INPUT_DEBOUNCE_MS = 300;

interface HeaderProps {
  standings: StandingsSnapshot | null;
  gamesCount: number | null;
  showPrimaryTabs: boolean;
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  homeUrl: string;
  onGoHome: () => void;
  availableDates: readonly IsoDate[];
  selectedDate: IsoDate | null;
  isHistorical: boolean;
  onSelectDate: (date: IsoDate) => void;
  onReturnLatest: () => void;
}

export function Header({
  standings,
  gamesCount,
  showPrimaryTabs,
  activeTab,
  onSelectTab,
  homeUrl,
  onGoHome,
  availableDates,
  selectedDate,
  isHistorical,
  onSelectDate,
  onReturnLatest,
}: HeaderProps) {
  const phaseModifier = standings
    ? `phase-badge phase-badge--${standings.season_phase}`
    : "phase-badge";

  const minDate = availableDates[0];
  const maxDate = availableDates[availableDates.length - 1];
  const currentIdx = selectedDate ? availableDates.indexOf(selectedDate) : -1;
  const prevDate = currentIdx > 0 ? availableDates[currentIdx - 1] : null;
  const nextDate =
    currentIdx >= 0 && currentIdx < availableDates.length - 1
      ? availableDates[currentIdx + 1]
      : null;

  const [draftDate, setDraftDate] = useState<string>(selectedDate ?? "");
  const debounceTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const clearDebounce = useCallback(() => {
    if (debounceTimerRef.current !== null) {
      clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
  }, []);

  useEffect(() => {
    clearDebounce();
    setDraftDate(selectedDate ?? "");
  }, [selectedDate, clearDebounce]);

  useEffect(() => clearDebounce, [clearDebounce]);

  const commitDraftDate = useCallback(
    (candidate: string) => {
      clearDebounce();
      if (isDateInputInBounds(candidate, minDate, maxDate)) {
        if (candidate !== selectedDate) {
          onSelectDate(candidate);
        }
      } else {
        setDraftDate(selectedDate ?? "");
      }
    },
    [clearDebounce, minDate, maxDate, selectedDate, onSelectDate]
  );

  const handleDateChange = (nextValue: string) => {
    setDraftDate(nextValue);
    clearDebounce();
    if (
      isDateInputInBounds(nextValue, minDate, maxDate) &&
      nextValue !== selectedDate
    ) {
      debounceTimerRef.current = setTimeout(() => {
        debounceTimerRef.current = null;
        onSelectDate(nextValue);
      }, DATE_INPUT_DEBOUNCE_MS);
    }
  };

  return (
    <header className="site-header">
      <div className="container">
        <div className="header-top">
          <div className="brand-block">
            <h1 className="site-title">
              <a
                href={homeUrl}
                className="site-title-link"
                onClick={(e) => {
                  if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
                  e.preventDefault();
                  onGoHome();
                }}
              >
                MLB Predictions
              </a>
            </h1>
            <p className="site-subtitle">
              Daily MLB team projections, strength ratings &amp; game win probabilities
            </p>
          </div>

          <div className="header-right">
            {standings && (
              <div className="meta-strip" aria-label="Snapshot metadata">
                <span className={phaseModifier}>
                  {standings.season} {formatPhaseLabel(standings.season_phase)}
                </span>
                <span className="meta-item tabular">
                  <span className="meta-label">Updated</span>
                  <span>{formatGeneratedAt(standings.generated_at)}</span>
                </span>
              </div>
            )}

            {selectedDate && availableDates.length > 0 && (
              <div
                className={`header-date-picker${isHistorical ? " header-date-picker--historical" : ""}`}
                role="group"
                aria-label="Snapshot date selector"
              >
                <button
                  id="header-prev-date"
                  type="button"
                  className="header-date-step"
                  disabled={!prevDate}
                  onClick={() => {
                    clearDebounce();
                    if (prevDate) onSelectDate(prevDate);
                  }}
                  aria-label="Previous available snapshot date"
                  title="Previous date"
                >
                  ‹
                </button>
                <input
                  id="header-date-input"
                  type="date"
                  className="header-date-input tabular"
                  value={draftDate}
                  min={minDate}
                  max={maxDate}
                  aria-label="Select snapshot date"
                  title={
                    minDate && maxDate
                      ? `Available dates: ${minDate} to ${maxDate}`
                      : undefined
                  }
                  onChange={(e) => handleDateChange(e.target.value)}
                  onBlur={() => commitDraftDate(draftDate)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      commitDraftDate(draftDate);
                    } else if (e.key === "Escape") {
                      clearDebounce();
                      setDraftDate(selectedDate ?? "");
                    }
                  }}
                />
                <button
                  id="header-next-date"
                  type="button"
                  className="header-date-step"
                  disabled={!nextDate}
                  onClick={() => {
                    clearDebounce();
                    if (nextDate) onSelectDate(nextDate);
                  }}
                  aria-label="Next available snapshot date"
                  title="Next date"
                >
                  ›
                </button>
                {isHistorical && (
                  <button
                    id="header-latest-btn"
                    type="button"
                    className="header-latest-btn"
                    onClick={() => {
                      clearDebounce();
                      onReturnLatest();
                    }}
                  >
                    Latest
                  </button>
                )}
              </div>
            )}
          </div>
        </div>

        {showPrimaryTabs && (
          <nav className="primary-nav" aria-label="Primary views">
            <button
              id="nav-tab-standings"
              type="button"
              className={`nav-tab${activeTab === "standings" ? " nav-tab--active" : ""}`}
              aria-current={activeTab === "standings" ? "page" : undefined}
              onClick={() => onSelectTab("standings")}
            >
              Standings
            </button>
            <button
              id="nav-tab-games"
              type="button"
              className={`nav-tab${activeTab === "games" ? " nav-tab--active" : ""}`}
              aria-current={activeTab === "games" ? "page" : undefined}
              onClick={() => onSelectTab("games")}
            >
              Upcoming Games
              {gamesCount !== null && (
                <span className="nav-count tabular">{gamesCount}</span>
              )}
            </button>
          </nav>
        )}
      </div>
    </header>
  );
}
