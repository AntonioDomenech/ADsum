using System.Text;
using System.Text.Json;

namespace ADsum.Desktop.Services;

internal sealed record LiveLine(TimeSpan Offset, string Text, bool IsFinal, TimeSpan? End = null)
{
    public string Timestamp => $"{(int)Offset.TotalHours:00}:{Offset.Minutes:00}:{Offset.Seconds:00}";
}

internal sealed record LiveDraft(IReadOnlyList<LiveLine> Lines, bool IsPartial, string Model = OpenAiLiveTranscription.Model)
{
    internal string ToText(bool includeTiming = false) => string.Join(Environment.NewLine + Environment.NewLine,
        Lines.Where(line => !string.IsNullOrWhiteSpace(line.Text))
             .Select(line => $"[{Range(line, includeTiming)}] {line.Text.Trim()}"));

    private static string Range(LiveLine line, bool includeTiming)
    {
        if (!includeTiming || line.End is not { } end || end <= line.Offset) return line.Timestamp;
        static string Stamp(TimeSpan t) => FormattableString.Invariant(
            $"{(int)t.TotalHours:00}:{t.Minutes:00}:{t.Seconds:00}.{t.Milliseconds:000}");
        return $"{Stamp(line.Offset)} - {Stamp(end)}";
    }
}

internal readonly record struct LiveChanges(int From, IReadOnlyList<LiveLine> Lines);

/// <summary>
/// The receiver can get deltas before a commit, and completions in any order.
/// Replace the partial text for the same item. The UI polls only the changed
/// tail at its normal meter cadence, avoiding one dispatcher post per token.
/// </summary>
internal sealed class LiveTranscript
{
    private sealed class Turn(string id)
    {
        internal readonly string Id = id;
        internal readonly StringBuilder Text = new();
        internal bool Final;
        internal bool Committed;
    }

    private readonly Lock _lock = new();
    private readonly List<Turn> _turns = [];
    private readonly List<TimeSpan> _offsets = [];
    private readonly Dictionary<int, TimeSpan> _ends = [];
    private readonly Dictionary<string, Turn> _items = new(StringComparer.Ordinal);
    private readonly Dictionary<string, Turn> _following = new(StringComparer.Ordinal);
    private int _ordered;
    private string _lastOrderedId = "";
    private int _dirtyFrom;
    private volatile bool _partial;
    private int _completed;

    internal int Completed => Volatile.Read(ref _completed);
    internal bool HasGaps => _partial;

    internal void BeginSession()
    {
        lock (_lock)
        {
            foreach (var turn in _items.Values)
            {
                if (turn.Final) continue;
                // A disconnected session cannot revise an earlier line again.
                // Keep its text and stop showing it as the active caption.
                turn.Final = true;
                _partial = true;
                _dirtyFrom = Math.Min(_dirtyFrom, _turns.LastIndexOf(turn));
            }
            _items.Clear();
            _following.Clear();
            _lastOrderedId = "";
            _ordered = _turns.Count;
            for (var i = _ordered; i < _offsets.Count; ++i) _ends.Remove(i);
            _offsets.RemoveRange(_ordered, _offsets.Count - _ordered);
            _completed = 0;
        }
    }

    internal void StartTurn(TimeSpan offset)
    {
        lock (_lock)
        {
            _offsets.Add(offset);
        }
    }

    // Use the time of the last submitted audio frame, not the arrival time
    // of the network reply. Empty turns do not stretch the preceding words.
    internal void EndTurn(TimeSpan end)
    {
        lock (_lock)
        {
            if (_offsets.Count > 0) _ends[_offsets.Count - 1] = end;
        }
    }

    internal void MarkPartial()
    {
        lock (_lock)
        {
            _partial = true;
        }
    }

    internal void Apply(JsonElement message)
    {
        var type = message.GetProperty("type").GetString();
        if (type is not ("input_audio_buffer.committed"
            or "conversation.item.input_audio_transcription.delta"
            or "conversation.item.input_audio_transcription.completed"
            or "conversation.item.input_audio_transcription.failed"))
        {
            return;
        }

        var id = message.GetProperty("item_id").GetString()!;
        lock (_lock)
        {
            if (!_items.TryGetValue(id, out var turn))
            {
                turn = new Turn(id);
                _items.Add(id, turn);
                _turns.Add(turn);
                if (_offsets.Count < _turns.Count)
                {
                    _offsets.Add(_offsets.LastOrDefault());
                }
            }

            if (type == "input_audio_buffer.committed")
            {
                if (turn.Committed)
                {
                    return;
                }
                turn.Committed = true;
                // The server's predecessor defines speech order, not the
                // order in which the independent ASR results finish.
                if (message.TryGetProperty("previous_item_id", out var previous))
                {
                    // Keep the link even when the previous item hasn't arrived.
                    // As each gap closes, place the whole chain in time order.
                    _following[previous.GetString() ?? ""] = turn;
                    while (_following.Remove(_lastOrderedId, out var next))
                    {
                        var index = _turns.LastIndexOf(next);
                        if (index != _ordered)
                        {
                            _turns.RemoveAt(index);
                            _turns.Insert(_ordered, next);
                            _dirtyFrom = Math.Min(_dirtyFrom, _ordered);
                        }
                        _ordered++;
                        _lastOrderedId = next.Id;
                    }
                }
                return;
            }

            if (turn.Final)
            {
                return;
            }
            _dirtyFrom = Math.Min(_dirtyFrom, _turns.LastIndexOf(turn));
            if (type == "conversation.item.input_audio_transcription.delta")
            {
                if (message.TryGetProperty("delta", out var delta))
                {
                    turn.Text.Append(delta.GetString());
                }
                return;
            }

            if (type == "conversation.item.input_audio_transcription.completed")
            {
                turn.Text.Clear().Append(message.GetProperty("transcript").GetString());
            }
            else
            {
                // Keep any text already received when one item fails.
                _partial = true;
            }
            turn.Final = true;
            Interlocked.Increment(ref _completed);
        }
    }

    internal LiveChanges TakeChanges()
    {
        lock (_lock)
        {
            var from = _dirtyFrom;
            if (from == _turns.Count) return new LiveChanges(from, []);
            var lines = new LiveLine[_turns.Count - from];
            for (var i = from; i < _turns.Count; i++)
            {
                lines[i - from] = LineAt(i);
            }
            _dirtyFrom = _turns.Count;
            return new LiveChanges(from, lines);
        }
    }

    internal LiveDraft Snapshot()
    {
        lock (_lock)
        {
            var lines = Enumerable.Range(0, _turns.Count).Select(LineAt)
                .Where(line => !string.IsNullOrWhiteSpace(line.Text)).ToArray();
            return new LiveDraft(lines, _partial || lines.Any(line => !line.IsFinal));
        }
    }

    private LiveLine LineAt(int index) =>
        new(_offsets[index], _turns[index].Text.ToString(), _turns[index].Final,
            _ends.TryGetValue(index, out var end) ? end : null);
}
