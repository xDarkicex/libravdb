import java.lang.management.ManagementFactory;
import java.nio.file.*;
import java.util.*;
import org.neo4j.dbms.api.DatabaseManagementServiceBuilder;
import org.neo4j.graphdb.GraphDatabaseService;
import org.neo4j.configuration.GraphDatabaseSettings;

// Run with the Neo4j Community distribution jars on the class path.
// The single embedded writer commits the same 1,024 IDs as BenchmarkMetadataEpoch.
class MetadataEpoch {
    static void commit(GraphDatabaseService db, String query, List<Map<String,String>> rows) {
        try (var tx = db.beginTx()) {
            try (var result = tx.execute(query, Map.of("rows", rows))) {
                while (result.hasNext()) result.next();
            }
            tx.commit();
        }
    }
    public static void main(String[] args) throws Exception {
        int n = Integer.parseInt(args[0]);
        var path = Files.createTempDirectory("neo-metadata-");
        System.out.println("Database: " + path);
        var service = new DatabaseManagementServiceBuilder(path)
            .setConfig(GraphDatabaseSettings.pagecache_memory, 512L << 20).build();
        try {
            var db = service.database("neo4j");
            var rows = new ArrayList<Map<String,String>>();
            for (int i=0; i<1024; i++)
                rows.add(Map.of("id",String.format(Locale.ROOT,"r%04d",i*73%1024),"title","same"));
            commit(db,"CREATE CONSTRAINT item_id FOR (i:Item) REQUIRE i.id IS UNIQUE",rows);
            commit(db,"UNWIND $rows AS r CREATE (:Item {id:r.id,title:r.title,keep:'retained',other:'value'})",rows);
            var query = "UNWIND $rows AS r MERGE (i:Item {id:r.id}) SET i.title=r.title";
            boolean alternate = args.length > 1 && args[1].equals("alternating");
            var changed = new ArrayList<Map<String,String>>();
            for (var row : rows) changed.add(Map.of("id",row.get("id"),"title","diff"));
            for (int i=0;i<16;i++) commit(db,query,alternate && i%2==0 ? changed : rows);
            var bean = (com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean();
            bean.setThreadAllocatedMemoryEnabled(true);
            long[] samples = new long[n];
            long bytes = bean.getTotalThreadAllocatedBytes();
            for (int i=0;i<n;i++) {
                long start = System.nanoTime();
                commit(db,query,alternate && i%2==0 ? changed : rows);
                samples[i] = System.nanoTime()-start;
            }
            long total = bean.getTotalThreadAllocatedBytes()-bytes;
            Arrays.sort(samples);
            for (int p : new int[]{500,950,990,999})
                System.out.printf(Locale.ROOT,"p%.1f %.1f us%n",p/10.0,samples[(n*p-1)/1000]/1000.0);
            System.out.println("JVM bytes/op " + total/n);
            String expected = alternate && n%2==1 ? "diff" : "same";
            try (var tx = db.beginTx(); var r = tx.execute("MATCH (i:Item) WHERE i.keep='retained' AND i.title=$expected RETURN count(i) AS n",Map.of("expected",expected))) {
                if (!Long.valueOf(1024).equals(r.next().get("n"))) throw new AssertionError();
            }
        } finally { service.shutdown(); }
    }
}
