package spaniel;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;

/** A single-writer stream over HTTP to a local Spaniel engine. */
public final class Spaniel implements AutoCloseable {
    private static final HttpClient HTTP = HttpClient.newBuilder()
            .proxy(HttpClient.Builder.NO_PROXY)
            .followRedirects(HttpClient.Redirect.NEVER)
            .version(HttpClient.Version.HTTP_1_1)
            .build();

    public static final class ApiError extends IOException {
        private static final long serialVersionUID = 1L;
        public final int status;
        public final transient JsonObject details;

        private ApiError(int status, JsonObject details) {
            super("spaniel: HTTP " + status + " " + details.get("code").getAsString()
                    + ": " + details.get("message").getAsString());
            this.status = status;
            this.details = details;
        }
    }

    private final String token;
    private String url;
    private long seq;
    private long version;
    private JsonObject end;

    /** Use port 8765 and an empty token for the default server. */
    public Spaniel(int port, String token, JsonArray questions) throws IOException {
        if (port < 1 || port > 65535) throw new IllegalArgumentException("invalid port");
        this.token = token;
        url = "http://127.0.0.1:" + port + "/v1/streams";
        var body = new JsonObject();
        body.add("questions", questions);
        var created = request("POST", "", "application/json", body.toString().getBytes(StandardCharsets.UTF_8));
        url += "/" + created.get("id").getAsString();
        adopt(created, "next_seq");
    }

    private JsonObject adopt(JsonObject reply, String next) {
        long sequence = reply.get(next).getAsLong();
        version = reply.get("version").getAsLong();
        seq = sequence;
        return reply;
    }

    private JsonObject request(String method, String path, String mime, byte[] data) throws IOException {
        if (end != null) throw new IllegalStateException("stream is closed");
        var req = HttpRequest.newBuilder(URI.create(url + path)).timeout(Duration.ofSeconds(120));
        if (token != null && !token.isEmpty()) req.header("Authorization", "Bearer " + token);
        if (mime != null) req.header("Content-Type", mime);
        req.method(method, data == null ? HttpRequest.BodyPublishers.noBody()
                                        : HttpRequest.BodyPublishers.ofByteArray(data));
        try {
            var res = HTTP.send(req.build(), HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            var body = JsonParser.parseString(res.body()).getAsJsonObject();
            if (res.statusCode() / 100 != 2) throw new ApiError(res.statusCode(), body.getAsJsonObject("error"));
            return body;
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            throw new IOException("stream request interrupted", ex);
        }
    }

    /** Pass null to use the server clock. Repeat an identical call after a lost reply. */
    public JsonObject send(byte[] image, Long timeMs, boolean gap) throws IOException {
        var mime = image.length >= 4 && image[0] == (byte) 0x89 && image[1] == 'P'
                && image[2] == 'N' && image[3] == 'G' ? "image/png" : "image/jpeg";
        var path = "/frames?seq=" + seq + "&version=" + version + "&gap=" + gap;
        if (timeMs != null) path += "&time_ms=" + timeMs;
        var result = request("POST", path, mime, image);
        seq++;
        return result;
    }

    /** Return current metadata and adopt its counters, skipping unacknowledged frame results. */
    public JsonObject refresh() throws IOException {
        return adopt(request("GET", "", null, null), "next_seq");
    }

    /** Replace the full question set while retaining unchanged answers. */
    public JsonObject replace(JsonArray questions) throws IOException {
        var body = new JsonObject();
        body.add("questions", questions);
        body.addProperty("version", version);
        var result = request("PUT", "/questions", "application/json", body.toString().getBytes(StandardCharsets.UTF_8));
        return adopt(result, "seq");
    }

    /** Clear votes and partial comparisons without closing the stream. */
    public JsonObject disconnect() throws IOException {
        return adopt(request("POST", "/gap?version=" + version, null, null), "seq");
    }

    /** Release the stream and collect unresolved temporal verdicts. */
    public JsonObject finish() throws IOException {
        if (end == null) end = request("DELETE", "", null, null);
        return end;
    }

    @Override public void close() throws IOException {
        finish();
    }
}
