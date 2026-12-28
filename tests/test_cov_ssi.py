import numpy as np
import pytest
import torch
from pydantic_core import ValidationError
from pytest_mock import MockerFixture
from scipy.signal import lfilter

from dynoma.constants import BASE_DTYPE
from dynoma.cov_ssi import CovSSI
from dynoma.exceptions import ModalIdentificationError
from dynoma.utils import compute_mac_value

TOLERANCE = 1e-3
cov_ssi_algorithm = CovSSI(
    frequency_max=5,
    frequency_min=0,
    order_max=5,
    order_min=1,
    order_steps=1,
    min_mpc=0.03,
    time_lag=1.2,
    number_of_fft_points=2**4,
    num_svd_plots=2,
    damping_max_value=10,
    frequency_noise_threshold=0.03,
    damping_noise_threshold=0.03,
    mac_noise_threshold=0.03,
    minimum_cluster_dimension=2,
    maximum_distance=0.03,
    continuous_mode=False,
)


def test_reorder_poles_should_return_expected_results(cov_ssi_not_clustered_modal_parameters):
    input_frequencies, input_damping_ratios, input_mode_shapes, input_orders = cov_ssi_not_clustered_modal_parameters

    expected_frequencies = np.array([[4.03, 20.76, 20.04], [5.17, 0.0, 18.3]])
    expected_damping = np.array([[3.95, 4.72, 1.83], [5.74, 0.0, 0.67]])
    expected_modes = np.array(
        [
            [
                [4.13e-05 - 2.02e-04j, -2.57e-04 + 4.14e-04j, -6.91e-05 + 1.41e-04j],
                [3.29e-05 + 2.03e-04j, 0.00e00 + 0.00e00j, 2.88e-05 + 7.15e-05j],
            ],
            [
                [-2.19e-04 + 1.18e-03j, 3.09e-05 - 1.68e-05j, -1.80e-04 + 5.66e-05j],
                [-9.19e-06 - 3.35e-04j, 0.00e00 + 0.00e00j, 3.61e-05 - 6.65e-05j],
            ],
            [
                [2.51e-05 - 1.21e-04j, 6.96e-05 - 7.52e-05j, 1.03e-04 + 1.49e-07j],
                [9.86e-06 - 4.80e-05j, 0.00e00 + 0.00e00j, -4.47e-05 - 2.98e-05j],
            ],
            [
                [-1.96e-06 - 7.48e-07j, 3.18e-05 - 5.61e-05j, -1.29e-05 + 2.24e-06j],
                [-7.36e-05 - 2.27e-04j, 0.00e00 + 0.00e00j, -7.19e-06 - 1.37e-05j],
            ],
            [
                [1.35e-04 - 8.93e-04j, 1.58e-03 - 1.15e-03j, 1.04e-03 + 8.04e-05j],
                [-1.00e-05 - 1.15e-04j, 0.00e00 + 0.00e00j, -3.68e-04 - 2.62e-04j],
            ],
            [
                [6.22e-05 - 3.23e-04j, 5.97e-04 - 4.21e-04j, 4.04e-04 + 3.58e-05j],
                [1.06e-05 - 1.30e-04j, 0.00e00 + 0.00e00j, -1.43e-04 - 1.26e-04j],
            ],
            [
                [4.48e-06 - 2.02e-05j, 3.70e-05 - 3.70e-05j, 2.15e-05 - 5.43e-05j],
                [-5.28e-07 - 1.70e-04j, 0.00e00 + 0.00e00j, 2.82e-05 - 1.85e-07j],
            ],
            [
                [-7.72e-06 - 4.42e-06j, 3.22e-05 + 3.06e-05j, -7.05e-07 + 5.55e-05j],
                [-3.73e-05 + 2.89e-04j, 0.00e00 + 0.00e00j, 1.62e-06 + 2.61e-05j],
            ],
        ]
    )
    steps = np.arange(40, 80 + 20, 20)
    oma_parameters = cov_ssi_algorithm._reorder_poles(
        frequencies=input_frequencies,
        damping_ratios=input_damping_ratios,
        mode_shapes=input_mode_shapes,
        model_orders=input_orders,
        steps=steps,
    )
    np.testing.assert_allclose(oma_parameters["frequencies"], expected_frequencies, atol=TOLERANCE)
    np.testing.assert_allclose(oma_parameters["damping_ratios"], expected_damping, atol=TOLERANCE)
    np.testing.assert_allclose(oma_parameters["mode_shapes"], expected_modes, atol=TOLERANCE)


def test_get_dashboard_graph_data_should_return_expected_results(
    cov_ssi_not_clustered_modal_parameters,
):
    input_freq, input_damping, input_modes, input_orders = cov_ssi_not_clustered_modal_parameters
    steps = np.arange(40, 80 + 20, 20)
    oma_parameters = cov_ssi_algorithm._reorder_poles(
        frequencies=input_freq,
        damping_ratios=input_damping,
        mode_shapes=input_modes,
        model_orders=input_orders,
        steps=steps,
    )
    reordered_poles_parameters = cov_ssi_algorithm._stability_poles_analysis(
        input_frequencies=oma_parameters["frequencies"],
        input_damping_ratios=oma_parameters["damping_ratios"],
        input_modes=oma_parameters["mode_shapes"],
    )

    frequency_by_stability, model_order_by_stability = cov_ssi_algorithm._create_dashboard_graph_data(
        stability_results=reordered_poles_parameters, model_orders=steps
    )

    expected_frequency_dict = {
        "new_pole": [4.03, 5.17, 20.76],
        "stable_pole": [],
        "stable_frequency_and_mac": [],
        "stable_frequency_and_damping_ratios": [],
        "stable_frequency": [],
    }

    expected_orders_dict = {
        "new_pole": [40.0, 40.0, 60.0],
        "stable_pole": [],
        "stable_frequency_and_mac": [],
        "stable_frequency_and_damping_ratios": [],
        "stable_frequency": [],
    }

    for key in [
        "new_pole",
        "stable_pole",
        "stable_frequency_and_mac",
        "stable_frequency_and_damping_ratios",
        "stable_frequency",
    ]:
        np.testing.assert_allclose(expected_frequency_dict[key], frequency_by_stability[key], atol=TOLERANCE)
        np.testing.assert_allclose(expected_orders_dict[key], model_order_by_stability[key], atol=TOLERANCE)


@pytest.mark.parametrize(
    "input_array",
    [
        np.array([0, 1, 2]),
        np.array([]),
        np.array([[[1, 2, 3], [4, 5, 6]]]),
    ],
)
def test_compute_impulse_response_should_raise_error_if_input_not_bi_dimensional(
    input_array,
):
    with pytest.raises(
        ModalIdentificationError,
        match=f"Input signals must be 2-dimensional, given input with {len(input_array.shape)} dimensions",
    ):
        cov_ssi_algorithm._compute_impulse_response(signal=input_array, time_step=0.5)


@pytest.mark.parametrize(
    "input_array",
    [
        np.array([0, 1, 2]),
        np.array([]),
        np.array([[[1, 2, 3], [4, 5, 6]]]),
    ],
)
def test_compute_impulse_response_opt_should_raise_error_if_input_not_bi_dimensional(
    input_array,
):
    with pytest.raises(
        ModalIdentificationError,
        match=f"Input signals must be 2-dimensional, given input with {len(input_array.shape)} dimensions",
    ):
        cov_ssi_algorithm._compute_impulse_response_optimized(signal=input_array, time_step=0.5)


@pytest.mark.parametrize(
    "input_array, expected_irf",
    [
        (
            np.array([[1, 0], [3, 2], [5, 4], [7, 6], [9, 8], [11, 10]]),
            np.array(
                [
                    [
                        [11.66666667, 4.81102495, 0.47236655, -2.05613229, -3.3469524],
                        [11.66666667, 4.81102495, 0.47236655, -2.05613229, -3.3469524],
                    ],
                    [
                        [11.66666667, 4.81102495, 0.47236655, -2.05613229, -3.3469524],
                        [11.66666667, 4.81102495, 0.47236655, -2.05613229, -3.3469524],
                    ],
                ]
            ),
        ),
        (
            np.array([[1, 0], [3, 2], [5, 4], [7, 6], [9, 10], [11, 12]]),
            np.array(
                [
                    [
                        [11.66666667, 4.81102495, 0.47236655, -2.05613229, -3.3469524],
                        [14.33333333, 5.72741066, -0.15745552, -2.70543723, -3.94196616],
                    ],
                    [
                        [14.33333333, 6.36888065, 1.10218862, -2.27256727, -4.53697992],
                        [17.88888889, 7.59072826, 0.36739621, -3.06616219, -5.3303316],
                    ],
                ]
            ),
        ),
    ],
)
def test_compute_correlation_should_return_expected_array(input_array, expected_irf):
    actual_irf = cov_ssi_algorithm._compute_impulse_response(signal=input_array, time_step=0.5)

    np.testing.assert_allclose(expected_irf, actual_irf, atol=TOLERANCE)


def test_compute_correlation_should_return_expected_array_with_number_of_channels_equal_to_2():
    input_array = np.array([[1, 0], [3, 2], [5, 4], [7, 6], [9, 8], [11, 10]])
    expected_irf = np.array(
        [
            [
                [11.66666667, 4.81102495, 0.47236655, -2.05613229, -3.3469524],
                [11.66666667, 4.81102495, 0.47236655, -2.05613229, -3.3469524],
            ],
            [
                [11.66666667, 4.81102495, 0.47236655, -2.05613229, -3.3469524],
                [11.66666667, 4.81102495, 0.47236655, -2.05613229, -3.3469524],
            ],
        ]
    )
    actual_irf = cov_ssi_algorithm._compute_impulse_response(signal=input_array, time_step=0.5)

    np.testing.assert_allclose(expected_irf, actual_irf, atol=TOLERANCE)


@pytest.mark.parametrize("optimized", [True, False])
def test_impulse_response_should_reject_sensors_by_time_layout(optimized):
    algorithm = CovSSI(frequency_max=5, frequency_min=0, number_of_fft_points=2**4, time_lag=1.2)
    sensors_by_time = np.ones((2, 20), dtype=BASE_DTYPE)
    method = algorithm._compute_impulse_response_optimized if optimized else algorithm._compute_impulse_response
    with pytest.raises(ModalIdentificationError, match=r"\(n_samples, n_channels\)"):
        method(signal=sensors_by_time, time_step=0.5)


def test_apply_should_reject_sensors_by_time_layout():
    algorithm = CovSSI(frequency_max=5, frequency_min=0, number_of_fft_points=2**4, time_lag=1.2)
    sensors_by_time = np.ones((2, 20), dtype=BASE_DTYPE)
    with pytest.raises(ModalIdentificationError, match=r"\(n_samples, n_channels\)"):
        algorithm.apply(signal=sensors_by_time, sampling_frequency=60)


def test_apply_should_pass_sensor_count_to_modal_identification(mocker: MockerFixture):
    algorithm = CovSSI(
        frequency_max=5,
        frequency_min=0,
        number_of_fft_points=2**4,
        time_lag=0.5,
        order_min=1,
        order_max=2,
        order_steps=1,
    )
    n_channels = 3
    signal = np.ones((30, n_channels), dtype=BASE_DTYPE)
    mocker.patch.object(
        CovSSI,
        "_compute_impulse_response_optimized",
        return_value=np.ones((n_channels, n_channels, 3), dtype=BASE_DTYPE),
    )
    mocker.patch.object(
        CovSSI,
        "_build_hankel_matrix",
        return_value=np.eye(4, dtype=BASE_DTYPE),
    )
    modal_mock = mocker.patch.object(
        CovSSI,
        "_perform_modal_identification",
        side_effect=ModalIdentificationError("stop-after-channel-check"),
    )
    with pytest.raises(ModalIdentificationError, match="stop-after-channel-check"):
        algorithm.apply(signal=signal, sampling_frequency=10.0, optimized=True)
    assert modal_mock.call_args.args[2] == n_channels


def test_apply_should_pass_arange_based_number_of_steps(mocker: MockerFixture):
    order_min, order_max, order_steps = 40, 70, 20
    algorithm = CovSSI(
        frequency_max=5,
        frequency_min=0,
        number_of_fft_points=2**4,
        time_lag=0.5,
        order_min=order_min,
        order_max=order_max,
        order_steps=order_steps,
    )
    n_channels = 2
    signal = np.ones((30, n_channels), dtype=BASE_DTYPE)
    mocker.patch.object(
        CovSSI,
        "_compute_impulse_response_optimized",
        return_value=np.ones((n_channels, n_channels, 3), dtype=BASE_DTYPE),
    )
    mocker.patch.object(
        CovSSI,
        "_build_hankel_matrix",
        return_value=np.eye(4, dtype=BASE_DTYPE),
    )
    modal_mock = mocker.patch.object(
        CovSSI,
        "_perform_modal_identification",
        side_effect=ModalIdentificationError("stop-after-step-count-check"),
    )
    expected_steps = len(np.arange(order_min, order_max + order_steps, order_steps))
    assert expected_steps == 3
    assert round((order_max - order_min) / order_steps + 1) == 2

    with pytest.raises(ModalIdentificationError, match="stop-after-step-count-check"):
        algorithm.apply(signal=signal, sampling_frequency=10.0, optimized=True)
    assert modal_mock.call_args.args[4] == expected_steps


def test__build_hankel_matrix_should_return_expected_arrays():
    input_array = np.array([[[1, 3, 5], [7, 9, 11]], [[0, 2, 4], [6, 8, 10]]])
    hankel_matrix = cov_ssi_algorithm._build_hankel_matrix(input_array)
    tensor_hankel_matrix = torch.tensor(hankel_matrix)
    u, s, _ = torch.linalg.svd(tensor_hankel_matrix)

    expected_u = np.array([[-0.7548654989621743, -0.6558796219403277], [-0.6558796219403278, 0.7548654989621745]])
    expected_s = np.array([12.560725391999933, 0.47767941840536315])
    np.testing.assert_allclose(expected_u, u, atol=TOLERANCE)
    np.testing.assert_allclose(expected_s, s, atol=TOLERANCE)


def test_modal_identification_should_raise_error_if_lstsq_raises_error(
    mocker: MockerFixture,
):
    mock_lstsq = mocker.patch("dynoma.cov_ssi.torch.linalg.lstsq")
    mock_lstsq.side_effect = ValueError
    u = torch.tensor(
        [
            [-0.33075111, 0.86229048, -0.38348249],
            [-0.91904106, -0.38662796, -0.0766965],
            [-0.21439972, 0.32706871, 0.92035799],
        ]
    )

    s = torch.tensor([1.72209340e01, 1.85457066e00, 2.86932054e-16])

    with pytest.raises(ModalIdentificationError, match="Modal identification cannot be performed."):
        cov_ssi_algorithm._perform_modal_identification(
            u=u, s=s, number_of_channels=2, time_step=1 / 10, number_of_steps=3
        )


def test_modal_identification_should_return_expected_arrays():
    u = torch.tensor(
        [
            [-0.33075111, 0.86229048, -0.38348249],
            [-0.91904106, -0.38662796, -0.0766965],
            [-0.21439972, 0.32706871, 0.92035799],
        ]
    )

    s = torch.tensor([1.72209340e01, 1.85457066e00, 2.86932054e-16])

    windowed_frequencies = np.array(
        [
            [1.02505279, 0.59401286, 0.59401268, 0.59401268, 0.59401268],
            [0.0, 5.06349182, 5.06349182, 5.06349182, 5.06349182],
            [0.0, 0.0, 64.53679657, 64.53679657, 64.53679657],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    windowed_damping_ratios = np.array(
        [
            [99.99999237, 100.0, 100.0, 100.0, 100.0],
            [0.0, 15.78631878, 15.78631878, 15.78631878, 15.78631878],
            [0.0, 0.0, 99.69942474, 99.69942474, 99.69942474],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    angular_frequencies = 2 * np.pi * windowed_frequencies
    ratios = windowed_damping_ratios / 100
    poles = angular_frequencies * (-ratios + 1j * np.sqrt(1 - ratios**2))
    poles[poles != 0] += cov_ssi_algorithm.DECAY_RATE
    expected_frequencies = np.abs(poles) / (2 * np.pi)
    expected_damping_ratios = np.zeros_like(expected_frequencies)
    np.divide(-100 * poles.real, np.abs(poles), out=expected_damping_ratios, where=poles != 0)

    actual_frequencies, actual_damping_ratios, _ = cov_ssi_algorithm._perform_modal_identification(
        u=u, s=s, number_of_channels=2, time_step=1 / 10, number_of_steps=5
    )
    np.testing.assert_allclose(expected_frequencies, actual_frequencies, atol=TOLERANCE)
    np.testing.assert_allclose(expected_damping_ratios, actual_damping_ratios, atol=TOLERANCE)


@pytest.mark.parametrize(
    "mode_shape_1, mode_shape_2, mac_value",
    [
        (
            np.array(
                [
                    -2.50155790272220e-06 - 3.25601943797008e-06j,
                    -0.000515547396818131 - 0.000516218487420379j,
                    -0.000960236589309833 - 0.000460088370616296j,
                    2.81774450565676e-05 - 0.000100310505827090j,
                    -0.00862364101195196 - 0.00420980172323539j,
                    -0.00308157353238295 - 0.00179158707534183j,
                    1.14026829002432e-05 + 8.36838247510715e-05j,
                    4.51689147044627e-05 - 1.73247105973111e-05j,
                ]
            ),
            np.array(
                [
                    -0.000561492302540442 - 7.48736716664220e-05j,
                    -0.000237221128475168 + 0.000987864898356125j,
                    -0.000185225301544795 + 0.000220627961673206j,
                    -3.93467820735593e-05 + 9.83497937507037e-05j,
                    -0.00217835683667423 + 0.00134431724959743j,
                    -0.000759000499279380 + 0.000343874726238863j,
                    -0.000107923865062948 - 2.06266752865337e-05j,
                    -7.08144101334980e-05 + 0.000201435020508188j,
                ]
            ),
            0.8493415879505946,
        ),
        (
            np.array([0, 0, 0, 0, 0, 0, 0, 0]),
            np.array(
                [
                    -0.000561492302540442 - 7.48736716664220e-05j,
                    -0.000237221128475168 + 0.000987864898356125j,
                    -0.000185225301544795 + 0.000220627961673206j,
                    -3.93467820735593e-05 + 9.83497937507037e-05j,
                    -0.00217835683667423 + 0.00134431724959743j,
                    -0.000759000499279380 + 0.000343874726238863j,
                    -0.000107923865062948 - 2.06266752865337e-05j,
                    -7.08144101334980e-05 + 0.000201435020508188j,
                ]
            ),
            0.0,
        ),
    ],
)
def test_get_stability_mac_value_should_return_expected_values(mode_shape_1, mode_shape_2, mac_value):
    actual_mac_value = compute_mac_value(mode_shape_1, mode_shape_2)
    np.testing.assert_allclose(mac_value, actual_mac_value, atol=TOLERANCE)


@pytest.mark.parametrize(
    "frequency_stability, damping_stability, mode_shape_stability, expected_stability_status",
    [(0, 1, 1, 0), (1, 1, 1, 1), (1, 0, 1, 2), (1, 1, 0, 3), (1, 0, 0, 4)],
)
def test_get_stability_pole_status_should_return_expected_values(
    frequency_stability,
    damping_stability,
    mode_shape_stability,
    expected_stability_status,
):
    actual_stability_status = cov_ssi_algorithm._get_stability_pole_status(
        frequency_stability=frequency_stability,
        damping_stability=damping_stability,
        mode_shape_stability=mode_shape_stability,
    )
    assert actual_stability_status == expected_stability_status


def test_oma_stability_check_should_return_each_pole_once(oma_stability_check_inputs):
    freq, damping, mode_shape = oma_stability_check_inputs
    ascending_frequency = [3, 0, 1, 2]

    actual = cov_ssi_algorithm._oma_stability_check(
        frequencies_1=freq,
        damping_ratio_1=damping,
        mode_shape_1=mode_shape,
        frequencies_2=freq,
        damping_ratio_2=damping,
        mode_shape_2=mode_shape,
    )

    np.testing.assert_array_equal(actual["stability_status"], [1, 1, 1, 1])
    np.testing.assert_allclose(actual["frequencies"], freq[ascending_frequency])
    np.testing.assert_allclose(actual["damping_ratios"], damping[ascending_frequency])
    np.testing.assert_allclose(actual["mode_shapes"], mode_shape[:, ascending_frequency], rtol=1e-6)
    np.testing.assert_allclose(actual["mac_values"], np.ones(4), rtol=1e-6)


@pytest.mark.parametrize(
    "candidates, expected_status, expected_mac",
    [
        ([(4.0, 1.0, [1, 0])], 0, 0.0),
        ([(2.0, 5.0, [0, 1]), (4.0, 1.0, [1, 0])], 4, 0.0),
        ([(2.0, 5.0, [0, 1]), (2.0, 1.0, [0, 1])], 3, 0.0),
        ([(2.0, 1.0, [0, 1]), (2.0, 5.0, [1, 0])], 2, 1.0),
        ([(2.0, 5.0, [1, 0]), (2.0, 1.0, [1, 0]), (4.0, 1.0, [1, 0])], 1, 1.0),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_oma_stability_check_should_keep_best_status(candidates, expected_status, expected_mac, reverse):
    frequencies, damping_ratios, modes = zip(*(reversed(candidates) if reverse else candidates), strict=True)

    actual = cov_ssi_algorithm._oma_stability_check(
        frequencies_1=np.array(frequencies),
        damping_ratio_1=np.array(damping_ratios),
        mode_shape_1=np.array(modes, dtype=complex).T,
        frequencies_2=np.array([2.0]),
        damping_ratio_2=np.array([1.0]),
        mode_shape_2=np.array([[1], [0]], dtype=complex),
    )

    np.testing.assert_array_equal(actual["stability_status"], [expected_status])
    if expected_status:
        np.testing.assert_allclose(actual["mac_values"], [expected_mac])


def test_stability_poles_analysis_should_return_expected_results(
    oma_poles_analysis_inputs,
):
    input_freq, input_damping_ratios, input_modes = oma_poles_analysis_inputs
    expected_stability_status = [[1, 2], [2, 4]]
    expected_frequency = [input_freq[:2, 1], input_freq[:2, 0]]
    expected_damping_ratios = [input_damping_ratios[:2, 1], input_damping_ratios[:2, 0]]
    expected_modes = [input_modes[:, :2, 1], input_modes[:, :2, 0]]

    stable_analysis = cov_ssi_algorithm._stability_poles_analysis(
        input_frequencies=input_freq, input_damping_ratios=input_damping_ratios, input_modes=input_modes
    )

    np.testing.assert_array_equal(np.array(expected_stability_status), np.array(stable_analysis["stability_status"]))
    np.testing.assert_allclose(np.array(expected_frequency), np.array(stable_analysis["frequencies"]), atol=TOLERANCE)
    np.testing.assert_allclose(
        np.array(expected_damping_ratios), np.array(stable_analysis["damping_ratios"]), atol=TOLERANCE
    )
    np.testing.assert_allclose(np.array(expected_modes), np.array(stable_analysis["mode_shapes"]), rtol=1e-6)


def test_clustering_analysis_should_return_expected_results(
    oma_clustering_analysis_inputs,
):
    frequencies, damping_ratios, mode_shapes = oma_clustering_analysis_inputs
    expected_frequencies = np.array([13.3170641850000, 18.3090731200000])
    expected_damping_ratios = np.array([1.87371760000000, 0.665719160000000])
    expected_mode_shapes = np.array(
        [
            [0.0342960612550388, 0.170535949409828],
            [0.0597403744751316, -0.167474017815051],
            [0.119046669269268, -0.118940923625027],
            [0.0205562892597795, -0.0342625975692678],
            [1, -1],
            [0.369020396050608, -0.422966711943501],
            [0.00511408381819312, 0.0623841556531359],
            [-0.00824802257262612, 0.0578322445516530],
        ]
    )
    expected_mode_shapes_complex = np.array(
        [
            [6.0228663200000004e-05 - 7.291538315e-06j, 2.88504789e-05 + 7.15172675e-05j],
            [7.117686793e-05 - 0.00011586282815j, 3.61854092e-05 - 6.652854e-05j],
            [0.0001712063065 - 0.0001829373825j, -4.47334219e-05 - 2.98634087e-05j],
            [3.0067387199999997e-05 + 1.1287546779999999e-05j, -7.19946901e-06 - 1.37194451e-05j],
            [0.0012968760244999999 - 0.0016770789649999999j, -0.000368060227 - 0.000262718917j],
            [0.0004958324035 - 0.0006046290995j, -0.000143565402 - 0.000126381681j],
            [8.84004602e-06 + 7.075716109999999e-06j, 2.82098312e-05 - 1.85450533e-07j],
            [-1.121701938e-05 - 9.305539594999999e-06j, 1.62134112e-06 + 2.61017355e-05j],
        ]
    )
    expected_cluster_dimensions = np.array([2, 2])
    expected_frequency_bounds = np.array([[13.0433142680000, 13.5908141020000], [18.3090731200000, 18.3090731200000]])
    expected_damping_bounds = np.array([[0.7549023836000002, 2.9925328164], [0.66571916, 0.66571916]])

    clustered_avt_parameters = cov_ssi_algorithm._cluster_modal_parameters(
        frequencies=frequencies,
        damping_ratios=damping_ratios,
        mode_shapes=mode_shapes,
        shuffle=False,
    )

    np.testing.assert_allclose(expected_frequencies, clustered_avt_parameters["frequencies"], atol=TOLERANCE)
    np.testing.assert_allclose(expected_damping_ratios, clustered_avt_parameters["damping_ratios"], atol=TOLERANCE)
    np.testing.assert_allclose(expected_mode_shapes, clustered_avt_parameters["real_mode_shapes"], atol=TOLERANCE)
    np.testing.assert_allclose(
        expected_mode_shapes_complex, clustered_avt_parameters["complex_mode_shapes"], atol=TOLERANCE
    )
    np.testing.assert_array_equal(expected_cluster_dimensions, clustered_avt_parameters["cluster_dimensions"])
    np.testing.assert_allclose(expected_frequency_bounds, clustered_avt_parameters["frequency_bounds"], atol=TOLERANCE)
    np.testing.assert_allclose(expected_damping_bounds, clustered_avt_parameters["damping_bounds"], atol=TOLERANCE)


def test_clustering_keeps_clusters_with_size_equal_to_minimum(
    oma_clustering_analysis_inputs,
):
    """With inclusive >=, size == minimum_cluster_dimension must be retained.

    The golden clustering inputs yield two clusters of size 2. Using
    minimum_cluster_dimension=2, a strict `>` filter would drop both;
    `>=` keeps them.
    """
    frequencies, damping_ratios, mode_shapes = oma_clustering_analysis_inputs
    algorithm = CovSSI(
        frequency_max=5,
        frequency_min=0,
        order_max=5,
        order_min=1,
        order_steps=1,
        min_mpc=0.03,
        time_lag=1.2,
        number_of_fft_points=2**4,
        num_svd_plots=2,
        damping_max_value=10,
        frequency_noise_threshold=0.03,
        damping_noise_threshold=0.03,
        mac_noise_threshold=0.03,
        minimum_cluster_dimension=2,
        maximum_distance=0.03,
        continuous_mode=False,
    )
    clustered = algorithm._cluster_modal_parameters(frequencies, damping_ratios, mode_shapes, shuffle=False)
    assert len(clustered["frequencies"]) == 2
    np.testing.assert_array_equal(clustered["cluster_dimensions"], np.array([2, 2]))


def test_cut_off_modal_parameters_should_raise_error_if_no_frequencies_are_found(mocker: MockerFixture):
    starting_freq = np.array(
        [
            [20.60149642, 20.60714496],
            [17.98357885, 18.20341701],
            [17.03772016, 17.68461956],
            [14.68287526, 16.94396167],
            [13.73128503, 14.30982869],
        ]
    )
    starting_damping_ratios = np.array(
        [
            [1.85193639, 1.81796949],
            [2.2386566, 2.90767225],
            [2.20124449, 2.52176972],
            [3.39373821, 2.36504159],
            [2.96149542, 2.76309934],
        ]
    )
    starting_modes = np.array(
        [
            [
                [1.15292664e-05 + 9.93356550e-06j, -1.16573733e-05 - 9.69428708e-06j],
                [-2.09786628e-06 - 4.48244393e-06j, 4.36248615e-07 + 3.42422464e-06j],
                [3.01742914e-06 - 2.09219752e-06j, 1.37680708e-07 - 1.18516506e-06j],
                [1.79883360e-06 + 3.32832992e-06j, -2.70839830e-06 + 2.07084851e-06j],
                [9.30543646e-06 - 1.57842919e-05j, 9.90147315e-07 + 3.09510189e-06j],
            ],
            [
                [-6.03891001e-06 - 4.81107032e-06j, 7.10678992e-06 + 5.25519153e-06j],
                [-3.02599411e-06 - 5.46216288e-06j, 5.94678067e-06 - 5.64775605e-07j],
                [1.20071882e-05 + 7.70896485e-06j, 4.07310342e-06 - 7.73063408e-06j],
                [-2.75364439e-06 - 6.97883003e-07j, -1.37005791e-05 - 4.72710859e-06j],
                [-3.72024455e-06 + 1.51853591e-05j, 1.48135290e-06 + 1.74831593e-06j],
            ],
        ]
    )
    mock_non_zero = mocker.patch("dynoma.cov_ssi.np.nonzero")
    mock_non_zero.return_value = np.array([[]])
    with pytest.raises(
        ModalIdentificationError,
        match="No frequencies found with thresholds: freq_min=0.0, freq_max=5.0, damp_max=10.0",
    ):
        cov_ssi_algorithm._cut_off_modal_parameters(
            frequencies=starting_freq,
            damping_ratios=starting_damping_ratios,
            mode_shapes=starting_modes,
            number_of_steps=1,
        )


def test_cut_off_modal_parameters_should_raise_error_if_no_frequencies_are_found_after_phase_collinearity(
    mocker: MockerFixture,
):
    starting_freq = np.array(
        [
            [20.60149642, 20.60714496],
            [17.98357885, 18.20341701],
            [17.03772016, 17.68461956],
            [14.68287526, 16.94396167],
            [13.73128503, 14.30982869],
        ]
    )
    starting_damping_ratios = np.array(
        [
            [1.85193639, 1.81796949],
            [2.2386566, 2.90767225],
            [2.20124449, 2.52176972],
            [3.39373821, 2.36504159],
            [2.96149542, 2.76309934],
        ]
    )
    starting_modes = np.array(
        [
            [
                [1.15292664e-05 + 9.93356550e-06j, -1.16573733e-05 - 9.69428708e-06j],
                [-2.09786628e-06 - 4.48244393e-06j, 4.36248615e-07 + 3.42422464e-06j],
                [3.01742914e-06 - 2.09219752e-06j, 1.37680708e-07 - 1.18516506e-06j],
                [1.79883360e-06 + 3.32832992e-06j, -2.70839830e-06 + 2.07084851e-06j],
                [9.30543646e-06 - 1.57842919e-05j, 9.90147315e-07 + 3.09510189e-06j],
            ],
            [
                [-6.03891001e-06 - 4.81107032e-06j, 7.10678992e-06 + 5.25519153e-06j],
                [-3.02599411e-06 - 5.46216288e-06j, 5.94678067e-06 - 5.64775605e-07j],
                [1.20071882e-05 + 7.70896485e-06j, 4.07310342e-06 - 7.73063408e-06j],
                [-2.75364439e-06 - 6.97883003e-07j, -1.37005791e-05 - 4.72710859e-06j],
                [-3.72024455e-06 + 1.51853591e-05j, 1.48135290e-06 + 1.74831593e-06j],
            ],
        ]
    )
    mock_non_zero = mocker.patch("dynoma.cov_ssi.np.nonzero")
    mock_non_zero.return_value = np.array([[0, 1]])
    mock_delete = mocker.patch("dynoma.cov_ssi.np.delete")
    mock_delete.return_value = np.array([])
    with pytest.raises(
        ModalIdentificationError,
        match="No frequencies found with thresholds: freq_min=0.0, freq_max=5.0, damp_max=10.0, min_mpc=0.03",
    ):
        cov_ssi_algorithm._cut_off_modal_parameters(
            frequencies=starting_freq,
            damping_ratios=starting_damping_ratios,
            mode_shapes=starting_modes,
            number_of_steps=1,
        )


def test_stability_poles_analysis_should_return_empty_dict_when_index_error_is_raised():
    stable_analysis = cov_ssi_algorithm._stability_poles_analysis(
        input_frequencies=np.array([[0.0, 0.0, 0.0]]),
        input_damping_ratios=np.array([[0.0, 0.0, 0.0]]),
        input_modes=np.array([[[0.0, 0.0, 0.0]]]),
    )

    assert len(stable_analysis["frequencies"][1]) == 0


@pytest.mark.parametrize(
    "stability_status, frequencies, damping_ratios, mode_shapes",
    [
        ([], [], [], []),
        (
            [np.array([0, 2, 3], dtype=np.int32)],
            [np.array([1.0, 2.0, 3.0], dtype=BASE_DTYPE)],
            [np.array([0.1, 0.2, 0.3], dtype=BASE_DTYPE)],
            [np.array([[1.0 + 0j, 2.0 + 0j, 3.0 + 0j], [4.0 + 0j, 5.0 + 0j, 6.0 + 0j]])],
        ),
    ],
)
def test_stability_pole_filter_should_raise_error_when_no_stable_poles(
    stability_status, frequencies, damping_ratios, mode_shapes
):
    with pytest.raises(ModalIdentificationError, match="No stable frequencies have been found."):
        cov_ssi_algorithm._stability_pole_filter(
            stability_status=stability_status,
            frequencies=frequencies,
            damping_ratios=damping_ratios,
            mode_shapes=mode_shapes,
        )


def test_cov_ssi_should_reject_zero_time_lag():
    with pytest.raises(ValidationError):
        CovSSI(frequency_max=5, frequency_min=0, number_of_fft_points=2**4, time_lag=0)


@pytest.mark.parametrize("optimized", [True, False])
def test_impulse_response_should_raise_error_when_impulse_channels_invalid(optimized):
    algorithm = CovSSI(
        frequency_max=5,
        frequency_min=0,
        number_of_fft_points=2**4,
        time_lag=1e-12,
    )
    signal = np.ones((10, 2), dtype=BASE_DTYPE)
    method = algorithm._compute_impulse_response_optimized if optimized else algorithm._compute_impulse_response
    with pytest.raises(ModalIdentificationError, match="time_lag"):
        method(signal=signal, time_step=1.0)


def test_impulse_response_should_not_mutate_time_lag_when_clamping():
    algorithm = CovSSI(
        frequency_max=5,
        frequency_min=0,
        number_of_fft_points=2**4,
        time_lag=10.0,
    )
    original_time_lag = algorithm.time_lag
    signal = np.ones((4, 2), dtype=BASE_DTYPE)
    algorithm._compute_impulse_response(signal=signal, time_step=0.5)
    assert algorithm.time_lag == original_time_lag


@pytest.mark.parametrize(
    "input_signals",
    [np.array([]), np.array([0, 1]), np.array([[[1, 2, 3]], [[4, 5, 6]]])],
)
def test_cov_ssi_should_raise_error_if_input_not_well_defined(input_signals):
    with pytest.raises(
        ModalIdentificationError,
        match="Input signals must be 2-dimensional, given input with different dimension or empty",
    ):
        cov_ssi_algorithm.apply(signal=input_signals, sampling_frequency=60)


@pytest.mark.parametrize("optimized", [True, False])
def test_cov_ssi_should_raise_error_if_impulse_response_computation_fails(optimized, mocker: MockerFixture):
    algorithm = CovSSI(frequency_max=5, frequency_min=0, number_of_fft_points=2**4)
    signal = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])

    mocker.patch.object(CovSSI, "_compute_impulse_response", side_effect=ValueError("test"))
    mocker.patch.object(CovSSI, "_compute_impulse_response_optimized", side_effect=ValueError("test"))
    with pytest.raises(
        ModalIdentificationError,
        match="Impulse response computation failed: test",
    ):
        algorithm.apply(signal=signal, sampling_frequency=60, optimized=optimized)


def test_get_svd_plot_data_should_raise_if_dashboard_data_is_none():
    algorithm = CovSSI(
        frequency_max=5,
        frequency_min=0,
        number_of_fft_points=2**4,
        time_lag=1.2,
        continuous_mode=True,
    )
    signal = np.ones((64, 2), dtype=BASE_DTYPE)
    with pytest.raises(ModalIdentificationError, match="continuous_mode"):
        algorithm.get_svd_plot_data(
            signal=signal,
            sampling_frequency=60.0,
            dashboard_data=None,
        )


SAMPLING_FREQUENCY = 50.0
TRUE_FREQUENCIES = np.array([1.0, 2.5, 6.0])
TRUE_DAMPING_RATIO = 1.0


@pytest.fixture(scope="module")
def ambient_signal():
    """Response to white noise of three modes with known frequency and damping."""
    rng = np.random.default_rng(0)
    n_samples = int(1200 * SAMPLING_FREQUENCY)
    shapes = np.array([[0.4, 1, 0.8], [0.8, 0.3, -1], [1, -0.8, 0.5], [0.6, -0.5, -0.4]])
    signal = np.zeros((n_samples, len(shapes)))
    for frequency, shape in zip(TRUE_FREQUENCIES, shapes.T, strict=True):
        ratio = TRUE_DAMPING_RATIO / 100
        omega = 2 * np.pi * frequency / SAMPLING_FREQUENCY
        radius = np.exp(-ratio * omega)
        denominator = [1, -2 * radius * np.cos(omega * np.sqrt(1 - ratio**2)), radius**2]
        response = lfilter([0, 1], denominator, rng.standard_normal(n_samples))
        signal += np.outer(response / response.std(), shape)
    return signal + 0.02 * rng.standard_normal(signal.shape)


@pytest.fixture(scope="module")
def ambient_results(ambient_signal):
    algorithm = CovSSI(
        frequency_max=20, frequency_min=0, order_min=10, order_max=30, order_steps=2, time_lag=3, continuous_mode=False
    )
    results, dashboard_data = algorithm.apply(
        signal=ambient_signal, sampling_frequency=SAMPLING_FREQUENCY, optimized=False
    )
    plot_data = algorithm.get_svd_plot_data(
        signal=ambient_signal, sampling_frequency=SAMPLING_FREQUENCY, dashboard_data=dashboard_data
    )
    return algorithm, results, dashboard_data, plot_data


def test_apply_should_recover_known_damping(ambient_results):
    _, results, _, _ = ambient_results
    for frequency in TRUE_FREQUENCIES:
        index = np.argmin(np.abs(results["frequencies"] - frequency))
        np.testing.assert_allclose(results["frequencies"][index], frequency, rtol=0.01)
        np.testing.assert_allclose(results["damping_ratios"][index], TRUE_DAMPING_RATIO, atol=0.3)


def test_apply_should_count_each_mode_at_most_once_per_order(ambient_results):
    algorithm, results, _, _ = ambient_results
    n_orders = len(range(algorithm.order_min, algorithm.order_max + 1, algorithm.order_steps))
    assert results["cluster_dimensions"].max() <= n_orders - 1


def test_svd_plot_data_should_contain_each_pole_once(ambient_results):
    algorithm, _, dashboard_data, plot_data = ambient_results
    points = [
        (order, frequency)
        for status, frequencies in plot_data["frequencies"].items()
        for order, frequency in zip(plot_data["model_orders"][status], frequencies, strict=True)
    ]
    orders = dashboard_data["model_orders"]
    plotted = {order for order, _ in points}
    assert len(points) == len(set(points)) == np.isin(orders, list(plotted)).sum()
    assert len(plotted) == len(np.unique(orders)) - 1


@pytest.mark.parametrize("order_min, order_max", [(20, 20), (30, 20)])
def test_cov_ssi_should_reject_invalid_order_range(order_min, order_max):
    with pytest.raises(ModalIdentificationError, match="Minimum order must be less than maximum order"):
        CovSSI(frequency_max=5, frequency_min=0, order_min=order_min, order_max=order_max)


def test_modal_identification_should_support_orders_not_aligned_to_step():
    algorithm = CovSSI(frequency_max=5, frequency_min=0, order_min=2, order_max=5, order_steps=4)
    u = torch.eye(8, dtype=torch.float64).roll(1, dims=0)
    s = torch.ones(8, dtype=torch.float64)

    frequencies, damping_ratios, mode_shapes = algorithm._perform_modal_identification(u, s, 1, 0.1, 2)

    assert frequencies.shape == damping_ratios.shape == (6, 2)
    assert mode_shapes.shape == (1, 6, 2)


@pytest.mark.parametrize("order_min, order_max, order_steps", [(20, 41, 2), (10, 25, 10)])
def test_apply_should_support_orders_not_aligned_to_step(ambient_signal, order_min, order_max, order_steps):
    algorithm = CovSSI(
        frequency_max=20,
        frequency_min=0,
        order_min=order_min,
        order_max=order_max,
        order_steps=order_steps,
        minimum_cluster_dimension=1,
    )
    results, _ = algorithm.apply(signal=ambient_signal, sampling_frequency=SAMPLING_FREQUENCY, optimized=False)
    assert np.abs(results["frequencies"] - 6.0).min() < 0.1
