import type { IsoDate, SnapshotOrigin } from "../types";
import { formatIsoDateLong } from "../lib/format";

interface HistoricalBannerProps {
  availableDates: readonly IsoDate[];
  selectedDate: IsoDate;
  requestedDate: IsoDate | null;
  nearestDate: IsoDate | null;
  snapshotOrigin: SnapshotOrigin | null;
  onSelectDate: (date: IsoDate) => void;
  onReturnLive: () => void;
}

export function HistoricalBanner({
  availableDates,
  selectedDate,
  requestedDate,
  nearestDate,
  snapshotOrigin,
  onSelectDate,
  onReturnLive,
}: HistoricalBannerProps) {
  const minDate = availableDates[0];
  const maxDate = availableDates[availableDates.length - 1];
  const currentIdx = availableDates.indexOf(selectedDate);
  const prevDate = currentIdx > 0 ? availableDates[currentIdx - 1] : null;
  const nextDate =
    currentIdx >= 0 && currentIdx < availableDates.length - 1
      ? availableDates[currentIdx + 1]
      : null;

  const isMissingRequested =
    requestedDate !== null && !availableDates.includes(requestedDate);

  return (
    <section
      id="historical-banner"
      className="banner banner--historical"
      aria-label="Historical snapshot viewer"
    >
      <div className="historical-info">
        <div className="historical-title-row">
          <span className="historical-heading">
            Historical Snapshot — {formatIsoDateLong(selectedDate)}
          </span>
          {snapshotOrigin === "live" && (
            <span className="origin-badge origin-badge--live">Live Snapshot</span>
          )}
          {snapshotOrigin === "backfill" && (
            <span className="origin-badge origin-badge--backfill">Backfill</span>
          )}
        </div>
        <p className="historical-note">
          {snapshotOrigin === "backfill"
            ? "Reconstructed from the finalized season schedule using the current model version."
            : snapshotOrigin === "live"
              ? "Preserved live snapshot published on this date."
              : "Browse archived daily standings and game win probabilities."}
        </p>
      </div>

      <div className="historical-controls">
        <button
          id="historical-prev-date"
          type="button"
          className="date-stepper-btn"
          disabled={!prevDate}
          onClick={() => prevDate && onSelectDate(prevDate)}
          aria-label="Previous available snapshot date"
        >
          ← Prev
        </button>

        <input
          id="historical-date-picker"
          type="date"
          className="date-input tabular"
          value={selectedDate}
          min={minDate}
          max={maxDate}
          aria-label="Select historical snapshot date"
          onChange={(e) => {
            if (e.target.value) onSelectDate(e.target.value);
          }}
        />

        <button
          id="historical-next-date"
          type="button"
          className="date-stepper-btn"
          disabled={!nextDate}
          onClick={() => nextDate && onSelectDate(nextDate)}
          aria-label="Next available snapshot date"
        >
          Next →
        </button>

        <button
          id="historical-return-live"
          type="button"
          className="secondary-btn"
          onClick={onReturnLive}
        >
          Latest View
        </button>
      </div>

      {isMissingRequested && nearestDate && (
        <div className="historical-missing-alert" role="alert">
          <span>
            No snapshot exists for <strong>{requestedDate}</strong>. Showing the nearest
            available date (<strong>{nearestDate}</strong>).
          </span>
          <button
            type="button"
            className="secondary-btn"
            onClick={() => onSelectDate(nearestDate)}
          >
            Jump to {nearestDate}
          </button>
        </div>
      )}
    </section>
  );
}
