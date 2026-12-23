import React from "react";

const descriptions = {
  digest_only: "Definition withheld for privacy or size. Exact instructions cannot be reconstructed.",
  missing: "Historical record without a usable fingerprint.",
  fingerprint_only: "Historical fingerprint only. Original instructions were not saved.",
  invalid: "Invalid evaluator identity. The saved metadata and fingerprint disagree.",
};
export function EvaluatorDefinition({ status, definition }) {
  if (!status) return null;
  if (status !== "exact" || !definition) return <p className="text-xs mt-1">{descriptions[status] || "Definition unavailable"}</p>;
  return <details className="mt-2 min-w-0 text-xs">
    <summary className="cursor-pointer">View saved evaluator definition · {definition.schema}</summary>
    <pre className="whitespace-pre-wrap break-all mt-2 max-h-72 overflow-auto">{JSON.stringify(definition, null, 2)}</pre>
  </details>;
}
