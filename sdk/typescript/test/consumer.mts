// Check the built declarations without @types/node supplying browser consumers' globals.
import { Spaniel } from "@spaniel/client";
import { Spaniel as NodeClient } from "@spaniel/client/node";

await using stream = await new Spaniel().connect("Is the gate closed?");
await stream.refresh();
const sequence: number = stream.nextSeq;
for await (const result of new NodeClient().watch("-", "How many cars?", { sampling: "latest" })) {
  console.log(sequence, result.dropped);
}
