import matplotlib.pyplot as plt
import math

x = [7, 5, 4, 3, 2, 1]
y = [80, 72, 65, 61, 55, 52]


def mean(values):
    return sum(values) / len(values)


def subtract_mean(values):
    result = []
    values_mean = mean(values)

    for value in values:
        result.append(value - values_mean)

    return result


def calculate_slope(x_values, y_values):
    x_deviation = subtract_mean(x_values)
    y_deviation = subtract_mean(y_values)

    numerator = 0
    denominator = 0

    for index in range(len(x_deviation)):
        numerator += x_deviation[index] * y_deviation[index]
        denominator += x_deviation[index] * x_deviation[index]

    return numerator / denominator


def calculate_regression(x_values, y_values):
    x_mean = mean(x_values)
    y_mean = mean(y_values)
    slope = calculate_slope(x_values, y_values)

    return y_mean - (x_mean * slope), slope


def predict(x_values, y_values, input_x):
    return (input_x * calculate_regression(x_values, y_values)[1]) + calculate_regression(x_values, y_values)[0]


def mse(x_values, y_values):
    squared_errors = []

    for index in range(len(x_values)):
        prediction = predict(x_values, y_values, x_values[index])
        squared_errors.append((prediction - y_values[index]) ** 2)

    return mean(squared_errors)


def rmse(x_values, y_values):
    return math.sqrt(mse(x_values, y_values))


def check_predictions(x_values, y_values):
    predictions = []

    for index in range(len(x_values)):
        predictions.append(
            (predict(x_values, y_values, x_values[index]), y_values[index])
        )

    return predictions


def sort_data(x_values, y_values):
    sorted_data = list(zip(x_values, y_values))
    sorted_data.sort()

    sorted_x, sorted_y = zip(*sorted_data)

    return sorted_x, sorted_y


def get_predictions(x_values, y_values):
    sorted_x, sorted_y = sort_data(x_values, y_values)

    predictions = []

    for input_x in sorted_x:
        predictions.append(predict(x_values, y_values, input_x))

    return predictions, sorted_x


def r2(x_values, y_values):
    total_squared_difference = 0
    y_mean = mean(y_values)

    for value in y_values:
        total_squared_difference += (value - y_mean) ** 2

    return 1 - ((mse(x_values, y_values) * len(y_values)) / total_squared_difference)


print("R² Score:", r2(x, y))

predicted_sorted, sorted_x = get_predictions(x, y)

plt.plot(
    sorted_x,
    predicted_sorted,
    color="red",
    label="Forecast",
)

plt.scatter(
    x,
    y,
    color="blue",
    label="Real",
)

plt.legend()
plt.grid()
plt.xlabel("x")
plt.ylabel("y")
plt.title("Regression Line")
plt.show()