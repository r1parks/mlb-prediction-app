import type { IsoDate, SnapshotOrigin } from "../types";
import { formatIsoDateLong, formatIsoDateShort } from "../lib/format";

interface HistoricalBannerProps {
  selectedDate: IsoDate;
  fallbackFromDate: IsoDate | null;
  snapshotOrigin: SnapshotOrigin | null;
}

export function HistoricalBanner({
  selectedDate,
  fallbackFromDate,
  snapshotOrigin,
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
            <span className="historical-date--full">
              Viewing Snapshot — {formatIsoDateLong(selectedDate)}
            </span>
            <span className="historical-date--short">
              Viewing {formatIsoDateShort(selectedDate)}
            </span>
          </span>
          {snapshotOrigin === "live" && (
            <span className="origin-badge origin-badge--live">Live</span>
          )}
          {snapshotOrigin === "backfill" && (
            <span className="origin-badge origin-badge--backfill">Backfill</span>
          )}
        </div>
        <p className="historical-note">
          All standings, team stats, and matchups stay pinned to this date until you change it in the header.
        </p>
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
