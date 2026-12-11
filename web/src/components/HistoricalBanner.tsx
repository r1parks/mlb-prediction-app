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
  const isMissingRequested =
    requestedDate !== null && !availableDates.includes(requestedDate);

  return (
    <section
      id="historical-banner"
      className="banner banner--historical"
      aria-label="Historical snapshot notice"
    >
      <div className="historical-info">
        <div className="historical-title-row">
          <span className="historical-heading">
            Viewing Snapshot — {formatIsoDateLong(selectedDate)}
          </span>
          {snapshotOrigin === "live" && (
            <span className="origin-badge origin-badge--live">Live Snapshot</span>
          )}
          {snapshotOrigin === "backfill" && (
            <span className="origin-badge origin-badge--backfill">Backfill</span>
          )}
        </div>
        <p className="historical-note">
          All standings, team stats, and matchups stay pinned to this date until you change it in the header.
        </p>
      </div>

      <div className="historical-controls">
        <button
          id="historical-return-live"
          type="button"
          className="secondary-btn"
          onClick={onReturnLive}
        >
          Back to Latest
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
