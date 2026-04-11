import time


def high_emission_task(numbers):
    print("Starting inefficient computation...")
    start_time = time.time()

    results = []
    for i in range(len(numbers)):
        row = []
        for j in range(len(numbers)):
            value = (numbers[i] * numbers[j]) % (i + 1)
            row.append(value)
        results.append(row)

    flattened = []
    for row in results:
        for item in row:
            flattened.append(item)

    total = 0
    for value in flattened:
        total += value

    sorted_values = sorted(flattened)
    smallest = sorted_values[0]
    largest = sorted_values[-1]

    first_item = list(flattened)[0]

    end_time = time.time()
    print(f"Finished in {end_time - start_time:.2f} seconds")

    return {
        "total": total,
        "smallest": smallest,
        "largest": largest,
        "first_item": first_item,
        "count": len(flattened),
    }


data = list(range(1, 2000))
for _ in range(5):
    report = high_emission_task(data)

print(report["total"])
