import Testing
@testable import SkyfallLiteRT

@Suite struct LiteRTScoreTests {
    @Test func preservesOrderIncludingTiesAndNone() throws {
        let scores: [Float] = [-4, -0.5, -0.5, -2]
        let result = try Session.checkedScores(expected: scores.count, count: UInt(scores.count)) {
            scores[Int($0)]
        }
        #expect(result == scores.map(Double.init))
    }

    @Test(arguments: [UInt(0), 1, 3, UInt.max])
    func rejectsWrongCountBeforeReading(count: UInt) {
        #expect(throws: InvalidScores.self) {
            try Session.checkedScores(expected: 2, count: count) { _ in
                Issue.record("must check candidate count before reading a score")
                return -1
            }
        }
    }

    @Test func rejectsEmptyVector() {
        #expect(throws: InvalidScores.self) {
            try Session.checkedScores(expected: 0, count: 0) { _ in -1 }
        }
    }

    @Test(arguments: [UInt(0), 1, 2])
    func rejectsMissingScoreWithoutShiftingLaterCandidates(missing: UInt) {
        #expect(throws: InvalidScores.self) {
            try Session.checkedScores(expected: 3, count: 3) { $0 == missing ? nil : -1 }
        }
    }

    @Test(arguments: [Float.nan, Float.infinity, -Float.infinity])
    func rejectsNonFiniteScores(value: Float) {
        #expect(throws: InvalidScores.self) {
            try Session.checkedScores(expected: 2, count: 2) { $0 == 0 ? -1 : value }
        }
    }

    @Test func propagatesReadFailure() {
        enum ReadError: Error { case failed }
        #expect(throws: ReadError.failed) {
            try Session.checkedScores(expected: 2, count: 2) { index in
                if index == 1 { throw ReadError.failed }
                return -1
            }
        }
    }
}
