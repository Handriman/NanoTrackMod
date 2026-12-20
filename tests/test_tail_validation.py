from nanotrack.utils.tail_validation import TailEarlyStopping


def test_patience_stops_ten_epochs_after_best():
    stopper = TailEarlyStopping(
        min_epoch=70, max_epoch=100, patience=10, min_delta=0.002)

    first = stopper.update(72, 0.680, 0.760)
    assert first['significant_improvement']
    assert not first['stop']

    for epoch in range(73, 82):
        assert not stopper.update(epoch, 0.681, 0.760)['stop']
    decision = stopper.update(82, 0.681, 0.760)

    assert decision['stop']
    assert decision['stop_reason'] == 'patience'
    assert decision['best']['epoch'] == 73
    assert decision['best']['ao'] == 0.681


def test_significant_improvement_resets_patience():
    stopper = TailEarlyStopping(
        min_epoch=70, max_epoch=100, patience=10, min_delta=0.002)
    stopper.update(70, 0.680, 0.750)
    for epoch in range(71, 80):
        stopper.update(epoch, 0.681, 0.750)

    reset = stopper.update(80, 0.682, 0.750)
    assert reset['significant_improvement']
    assert reset['epochs_without_improvement'] == 0
    for epoch in range(81, 90):
        assert not stopper.update(epoch, 0.682, 0.750)['stop']
    assert stopper.update(90, 0.682, 0.750)['stop']


def test_selection_uses_sr_only_for_equal_ao():
    stopper = TailEarlyStopping(
        min_epoch=70, max_epoch=100, patience=10, min_delta=0.002)
    stopper.update(70, 0.680, 0.760)
    stopper.update(71, 0.680, 0.770)
    decision = stopper.update(72, 0.681, 0.700)

    assert decision['best'] == {
        'epoch': 72,
        'ao': 0.681,
        'sr': 0.700,
    }


def test_maximum_epoch_is_hard_stop():
    stopper = TailEarlyStopping(
        min_epoch=70, max_epoch=100, patience=10, min_delta=0.002)
    for epoch in range(91, 100):
        stopper.update(epoch, epoch / 100, 0.8)
    decision = stopper.update(100, 1.0, 0.8)

    assert decision['stop']
    assert decision['stop_reason'] == 'max_epoch'
