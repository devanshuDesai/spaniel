import com.google.gson.JsonArray;
import com.google.gson.JsonParser;
import com.google.gson.JsonSyntaxException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import spaniel.Spaniel;

/** tests/native_smoke.py truncates replies only after the server commits them. */
public final class Recovery {
    private interface Call { void run() throws IOException; }

    private static void lost(Call call) throws IOException {
        try {
            call.run();
            throw new AssertionError("Expected a truncated reply");
        } catch (JsonSyntaxException expected) {
            // The counters should remain unchanged.
        }
    }

    public static void main(String[] args) throws Exception {
        if (!Recovery.class.desiredAssertionStatus()) throw new IllegalStateException("Run with -ea");
        byte[] image = Files.readAllBytes(Path.of(System.getenv("SPANIEL_TEST_FRAME")));
        int port = Integer.parseInt(System.getenv("SPANIEL_PORT"));
        JsonArray qs = JsonParser.parseString("""
                [{"id":"red","text":"Red?","filter":{"votes":3}}]
                """).getAsJsonArray();
        try (var stream = new Spaniel(port, System.getenv("SPANIEL_TOKEN"), qs)) {
            lost(() -> stream.send(image, 0L, false));
            var first = stream.send(image, 0L, false);
            assert first.get("seq").getAsInt() == 0 && first.getAsJsonArray("changes").size() == 0;
            lost(() -> stream.send(image, 200L, false));
            qs.add(JsonParser.parseString("{\"id\":\"blue\",\"text\":\"Blue?\"}"));
            lost(() -> stream.replace(qs));
            try {
                stream.send(image, 400L, false);
                throw new AssertionError("Expected a version conflict");
            } catch (Spaniel.ApiError conflict) {
                assert conflict.details.get("code").getAsString().equals("version_conflict");
            }
            var current = stream.refresh();
            assert current.get("version").getAsInt() == 2 && current.get("next_seq").getAsInt() == 2;
            assert current.getAsJsonArray("questions").get(1).getAsJsonObject().get("id").getAsString().equals("blue");
            var third = stream.send(image, 400L, false);
            assert third.getAsJsonArray("changes").get(0).getAsJsonObject().get("id").getAsString().equals("red");
            assert stream.replace(current.getAsJsonArray("questions")).get("version").getAsInt() == 2;
            lost(() -> stream.send(image, 600L, false));
            assert stream.disconnect().get("seq").getAsInt() == 4;
            assert stream.send(image, 800L, false).get("seq").getAsInt() == 4;
            lost(() -> stream.send(image, 1000L, false));
            qs.remove(1);
            stream.replace(qs);
            var last = stream.send(image, 1200L, false);
            assert last.get("seq").getAsInt() == 6 && last.get("version").getAsInt() == 3;
        }
    }
}
