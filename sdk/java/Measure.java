import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import java.nio.file.Files;
import java.nio.file.Path;
import spaniel.Spaniel;

public class Measure {
    public static void main(String[] paths) throws Exception {
        if (paths.length == 0) throw new IllegalArgumentException("pass JPEG or PNG files in capture order");
        int port = Integer.parseInt(System.getenv().getOrDefault("SPANIEL_PORT", "8765"));
        var crew = new JsonObject();
        crew.addProperty("id", "crew");
        crew.addProperty("type", "count");
        crew.addProperty("text", "How many workers are visible?");
        var questions = new JsonArray();
        questions.add(crew);
        try (var stream = new Spaniel(port, System.getenv("SPANIEL_TOKEN"), questions)) {
            for (int i = 0; i < paths.length; i++) {
                if (i == 3) {
                    crew.addProperty("text", "How many workers are wearing orange vests?");
                    System.out.println(stream.replace(questions));
                }
                byte[] frame = Files.readAllBytes(Path.of(paths[i]));
                System.out.println(stream.send(frame, 200L * i, false));
            }
            System.out.println(stream.finish());
        }
    }
}
