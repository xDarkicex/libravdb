package libravdb

import (
	"strings"
	"testing"
)

var ftsWorkloadSink bool

func BenchmarkSimpleFTSWorkloads(b *testing.B) {
	for _, tc := range []struct{ name, text, term string }{
		{"missing_lower", strings.Repeat("durable lexical scan content ", 1024), "missing"},
		{"present_lower", strings.Repeat("durable lexical scan content ", 1024), "content"},
		{"present_late", strings.Repeat("durable lexical scan content ", 1024) + " needle", "needle"},
		{"missing_upper_late", strings.Repeat("durable lexical scan content ", 1024) + " X", "missing"},
		{"missing_unicode_late", strings.Repeat("durable lexical scan content ", 1024) + " K", "missing"},
		{"missing_upper", strings.Repeat("DURABLE lexical scan content ", 1024), "missing"},
		{"missing_unicode", strings.Repeat("durable lexical scan K content ", 1024), "missing"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				ftsWorkloadSink = containsSimpleFTSTerm(tc.text, tc.term)
			}
		})
	}
}
