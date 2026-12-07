import { formatGeneratedAt } from "../lib/format";

interface StaleBannerProps {
  generatedAt: string;
}

export function StaleBanner({ generatedAt }: StaleBannerProps) {
  return (
    <div id="stale-data-banner" className="banner banner--stale" role="status">
      <span>
        <strong>Stale data notice:</strong> The latest snapshot was generated more than
        36 hours ago ({formatGeneratedAt(generatedAt)}). Projections will refresh after
        the next scheduled pipeline run.
      </span>
    </div>
  );
}
