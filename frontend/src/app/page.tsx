
"use client";

import { useState } from "react";
import {
  FileText,
  Upload,
  Send,
  LoaderCircle,
  Search,
  CheckCircle2,
  AlertCircle,
} from "lucide-react";

const API_BASE = "http://localhost:8000";

type RetrievedChunk = {
  id?: string;
  text: string;
  page_number?: number;
  distance?: number;
};

type Message = {
  role: "user" | "assistant";
  content: string;
  chunks?: RetrievedChunk[];
};

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploaded, setUploaded] = useState(false);
  const [uploadMessage, setUploadMessage] = useState("");
  const [error, setError] = useState("");

  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [asking, setAsking] = useState(false);

  async function handleUpload() {
    if (!file) {
      setError("Please select a PDF first.");
      return;
    }

    setUploading(true);
    setError("");
    setUploadMessage("");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API_BASE}/api/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Upload failed.");
      }

      setUploaded(true);
      setUploadMessage(
        `${data.filename} indexed successfully. ${data.total_chunks} chunks created.`
      );
    } catch (err: unknown) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to upload the document."
      );
    } finally {
      setUploading(false);
    }
  }

  async function handleQuery() {
    const question = input.trim();

    if (!question) return;

    setMessages((previous) => [
      ...previous,
      { role: "user", content: question },
    ]);

    setInput("");
    setAsking(true);
    setError("");

    try {
      const response = await fetch(`${API_BASE}/api/query`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          query: question,
          top_k: 3,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Query failed.");
      }

      setMessages((previous) => [
        ...previous,
        {
          role: "assistant",
          content: data.answer || "No answer returned.",
          chunks: data.retrieved_snippets || [],
        },
      ]);
    } catch (err: unknown) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to query the backend."
      );
    } finally {
      setAsking(false);
    }
  }

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100">
      <div className="mx-auto max-w-6xl px-5 py-8">
        {/* Header */}
        <header className="mb-10 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="rounded-xl bg-blue-600 p-3">
              <FileText size={25} />
            </div>

            <div>
              <h1 className="text-2xl font-bold tracking-tight">
                DocuMind
              </h1>
              <p className="text-sm text-slate-400">
                Enterprise Document Intelligence
              </p>
            </div>
          </div>

          <div className="hidden items-center gap-2 rounded-full border border-slate-700 px-4 py-2 text-sm text-slate-400 sm:flex">
            <span className="h-2 w-2 rounded-full bg-green-500" />
            Semantic Vector Search
          </div>
        </header>

        <div className="grid gap-6 lg:grid-cols-[320px_1fr]">
          {/* Sidebar */}
          <aside className="space-y-6">
            <section className="rounded-2xl border border-slate-800 bg-slate-900 p-5">
              <h2 className="mb-4 text-lg font-semibold">
                Upload Document
              </h2>

              <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950 px-4 py-8 text-center transition hover:border-blue-500">
                <Upload className="mb-3 text-blue-400" size={30} />

                <span className="text-sm font-medium">
                  Select a PDF file
                </span>

                <span className="mt-1 text-xs text-slate-500">
                  PDF documents only
                </span>

                <input
                  type="file"
                  accept=".pdf,application/pdf"
                  className="hidden"
                  onChange={(event) => {
                    setFile(event.target.files?.[0] || null);
                    setUploaded(false);
                    setUploadMessage("");
                    setError("");
                  }}
                />
              </label>

              {file && (
                <div className="mt-4 flex items-center gap-3 rounded-lg bg-slate-800 p-3">
                  <FileText className="shrink-0 text-blue-400" size={20} />

                  <div className="min-w-0">
                    <p className="truncate text-sm font-medium">
                      {file.name}
                    </p>
                    <p className="text-xs text-slate-500">
                      {(file.size / 1024 / 1024).toFixed(2)} MB
                    </p>
                  </div>
                </div>
              )}

              <button
                onClick={handleUpload}
                disabled={!file || uploading}
                className="mt-4 flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 px-4 py-3 text-sm font-semibold transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {uploading ? (
                  <>
                    <LoaderCircle className="animate-spin" size={18} />
                    Processing PDF...
                  </>
                ) : (
                  <>
                    <Upload size={18} />
                    Upload & Index
                  </>
                )}
              </button>

              {uploaded && (
                <div className="mt-4 flex gap-2 rounded-lg bg-green-950/50 p-3 text-sm text-green-400">
                  <CheckCircle2 size={18} className="shrink-0" />
                  <p>{uploadMessage}</p>
                </div>
              )}
            </section>

            {/* Project status */}
            <section className="rounded-2xl border border-slate-800 bg-slate-900 p-5">
              <h2 className="mb-4 font-semibold">Pipeline Status</h2>

              <div className="space-y-3 text-sm">
                <div className="flex items-center justify-between">
                  <span className="text-slate-400">PDF Extraction</span>
                  <span className="text-green-400">Ready</span>
                </div>

                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Chunking</span>
                  <span className="text-green-400">Ready</span>
                </div>

                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Embeddings</span>
                  <span className="text-green-400">Ready</span>
                </div>

                <div className="flex items-center justify-between">
                  <span className="text-slate-400">Vector Database</span>
                  <span className="text-green-400">ChromaDB</span>
                </div>

                <div className="flex items-center justify-between">
                  <span className="text-slate-400">LLM Generation</span>
                  <span className="text-yellow-400">Mock</span>
                </div>
              </div>
            </section>
          </aside>

          {/* Chat area */}
          <section className="flex min-h-[650px] flex-col overflow-hidden rounded-2xl border border-slate-800 bg-slate-900">
            <div className="border-b border-slate-800 px-6 py-5">
              <h2 className="text-lg font-semibold">
                Document Chat
              </h2>
              <p className="mt-1 text-sm text-slate-400">
                Ask questions about your indexed documents
              </p>
            </div>

            <div className="flex-1 space-y-6 overflow-y-auto p-6">
              {messages.length === 0 && (
                <div className="flex h-full min-h-[350px] flex-col items-center justify-center text-center">
                  <div className="mb-4 rounded-2xl bg-slate-800 p-5">
                    <Search size={35} className="text-blue-400" />
                  </div>

                  <h3 className="text-lg font-semibold">
                    Start exploring your documents
                  </h3>

                  <p className="mt-2 max-w-sm text-sm text-slate-400">
                    Upload a PDF, then ask a question. DocuMind will
                    retrieve relevant passages from your document.
                  </p>
                </div>
              )}

              {messages.map((message, index) => (
                <div
                  key={index}
                  className={`flex ${
                    message.role === "user"
                      ? "justify-end"
                      : "justify-start"
                  }`}
                >
                  <div
                    className={`max-w-[90%] rounded-2xl p-4 ${
                      message.role === "user"
                        ? "bg-blue-600 text-white"
                        : "border border-slate-700 bg-slate-800"
                    }`}
                  >
                    <p className="whitespace-pre-wrap text-sm leading-7">
                      {message.content}
                    </p>

                    {message.chunks &&
                      message.chunks.length > 0 && (
                        <div className="mt-5 border-t border-slate-700 pt-4">
                          <h4 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">
                            Document Sources
                          </h4>

                          <div className="space-y-3">
                            {message.chunks.map((chunk, chunkIndex) => (
                              <div
                                key={chunk.id || chunkIndex}
                                className="rounded-lg border border-slate-700 bg-slate-900 p-3"
                              >
                                <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-blue-400">
                                  <FileText size={14} />
                                  Page {chunk.page_number ?? "Unknown"}

                                  {typeof chunk.distance === "number" && (
                                    <span className="text-slate-500">
                                      Distance: {chunk.distance.toFixed(4)}
                                    </span>
                                  )}
                                </div>

                                <p className="text-xs leading-6 text-slate-300">
                                  {chunk.text}
                                </p>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                  </div>
                </div>
              ))}

              {asking && (
                <div className="flex items-center gap-3 text-sm text-slate-400">
                  <LoaderCircle
                    className="animate-spin text-blue-400"
                    size={18}
                  />
                  Retrieving relevant document chunks...
                </div>
              )}
            </div>

            {error && (
              <div className="mx-6 mb-4 flex items-start gap-2 rounded-lg border border-red-900 bg-red-950/40 p-3 text-sm text-red-400">
                <AlertCircle size={18} className="shrink-0" />
                {error}
              </div>
            )}

            <div className="border-t border-slate-800 p-5">
              <form
                onSubmit={(event) => {
                  event.preventDefault();
                  handleQuery();
                }}
                className="flex items-center gap-3"
              >
                <input
                  value={input}
                  onChange={(event) => setInput(event.target.value)}
                  placeholder="Ask something about your document..."
                  className="min-w-0 flex-1 rounded-xl border border-slate-700 bg-slate-950 px-4 py-3 text-sm outline-none transition focus:border-blue-500"
                />

                <button
                  type="submit"
                  disabled={!input.trim() || asking}
                  className="rounded-xl bg-blue-600 p-3 transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-50"
                  aria-label="Send question"
                >
                  {asking ? (
                    <LoaderCircle className="animate-spin" size={20} />
                  ) : (
                    <Send size={20} />
                  )}
                </button>
              </form>

              <p className="mt-3 text-center text-xs text-slate-500">
                Current prototype uses semantic retrieval and a mock
                response generator.
              </p>
            </div>
          </section>
        </div>
      </div>
    </main>
  );
}
