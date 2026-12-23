import type {
  DriftRequest,
  DriftResponse,
  ForecastRequest,
  ForecastResponse,
  HealthResponse,
  ModelRecord,
  ModelStage,
  ScenarioRequest,
  ScenarioSummary,
} from "./types";

export class BpeApiError extends Error {
  public readonly status: number;
  public readonly details?: unknown;

  constructor(message: string, status: number, details?: unknown) {
    super(message);
    this.name = "BpeApiError";
    this.status = status;
    this.details = details;
  }
}

export interface BpeClientOptions {
  baseUrl?: string;
  apiPrefix?: string;
  apiKey?: string;
  timeoutMs?: number;
}

export class BpeApiClient {
  private readonly baseUrl: string;
  private readonly apiPrefix: string;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;

  constructor(options: BpeClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "http://localhost:8000").replace(/\/+$/, "");
    this.apiPrefix = "/" + (options.apiPrefix ?? "/api/v1").replace(/^\/+|\/+$/g, "");
    this.apiKey = options.apiKey;
    this.timeoutMs = options.timeoutMs ?? 15000;
  }

  private async request<T>(
    method: string,
    path: string,
    body?: unknown,
    versioned = true,
  ): Promise<T> {
    const cleanPath = "/" + path.replace(/^\/+/, "");
    const url = versioned
      ? `${this.baseUrl}${this.apiPrefix}${cleanPath}`
      : `${this.baseUrl}${cleanPath}`;

    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);

    const headers: Record<string, string> = {
      Accept: "application/json",
      "Content-Type": "application/json",
    };
    if (this.apiKey) {
      headers["X-API-Key"] = this.apiKey;
    }

    try {
      const response = await fetch(url, {
        method,
        headers,
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal: controller.signal,
      });

      const text = await response.text();
      const parsed = text ? JSON.parse(text) : null;

      if (!response.ok) {
        const message =
          parsed && typeof parsed.message === "string"
            ? parsed.message
            : `HTTP ${response.status} on ${method} ${path}`;
        throw new BpeApiError(message, response.status, parsed);
      }

      return parsed as T;
    } finally {
      clearTimeout(timer);
    }
  }

  health(): Promise<HealthResponse> {
    return this.request<HealthResponse>("GET", "/health", undefined, false);
  }

  forecast(payload: ForecastRequest): Promise<ForecastResponse> {
    return this.request<ForecastResponse>("POST", "/predict/forecast", payload);
  }

  simulateScenario(payload: ScenarioRequest): Promise<ScenarioSummary> {
    return this.request<ScenarioSummary>("POST", "/predict/scenario", payload);
  }

  evaluateDrift(payload: DriftRequest): Promise<DriftResponse> {
    return this.request<DriftResponse>("POST", "/mlops/drift", payload);
  }

  listModels(name?: string): Promise<ModelRecord[]> {
    const query = name ? `?name=${encodeURIComponent(name)}` : "";
    return this.request<ModelRecord[]>("GET", `/mlops/models${query}`);
  }

  promoteModel(name: string, version: string, stage: ModelStage): Promise<ModelRecord> {
    const query = `?stage=${encodeURIComponent(stage)}`;
    return this.request<ModelRecord>(
      "POST",
      `/mlops/models/${encodeURIComponent(name)}/${encodeURIComponent(version)}/promote${query}`,
    );
  }
}

export const defaultClient = new BpeApiClient();
