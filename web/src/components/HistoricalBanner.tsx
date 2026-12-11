import type { IsoDate, SnapshotOrigin } from "../types";
import { formatIsoDateLong } from "../lib/format";

interface HistoricalBannerProps {
  selectedDate: IsoDate;
  fallbackFromDate: IsoDate | null;
  snapshotOrigin: SnapshotOrigin | null;
  onReturnLive: () => void;
}

export function HistoricalBanner({
  selectedDate,
  fallbackFromDate,
  snapshotOrigin,
  onReturnLive,
}: HistoricalBannerProps) {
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

      {fallbackFromDate && (
        <div className="historical-missing-alert" role="alert">
          <span>
            No snapshot exists for <strong>{fallbackFromDate}</strong>. Showing the nearest
            available date (<strong>{selectedDate}</strong>).
          </span>
        </div>
      )}
    </section>
  );
}
