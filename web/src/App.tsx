import type {
  GamesSnapshot,
  SnapshotIndex,
  StandingsSnapshot,
} from "./types";

export interface AppDataBundle {
  index: SnapshotIndex | null;
  standings: StandingsSnapshot | null;
  games: GamesSnapshot | null;
}

export function App() {
  const dataBaseUrl =
    import.meta.env.VITE_DATA_BASE_URL ?? "https://mlb-data.bobparks.info";

  return (
    <main>
      <h1>MLB Predictions</h1>
      <p>Prototype v1 scaffold — data origin: {dataBaseUrl}</p>
    </main>
  );
}

export default App;
