
// ==========================================
// INVESTIQ - FINANCIAL INTELLIGENCE DASHBOARD
// Stable dashboard implementation
// ==========================================

const API_URL = "/api/metrics";

let revenueChartInstance = null;
let incomeChartInstance = null;


// ==========================================
// 1. FINANCIAL VALUE HELPERS
// ==========================================

function parseFinancialValue(value) {
    if (value === null || value === undefined) {
        return 0;
    }

    const cleaned = String(value).replace(/[$,]/g, "");
    const match = cleaned.match(/-?\d+(\.\d+)?/);

    return match ? Number(match[0]) : 0;
}


function formatBillions(value) {
    return "$" + (value / 1000).toLocaleString("en-US", {
        minimumFractionDigits: 1,
        maximumFractionDigits: 1
    }) + "B";
}


function formatMillions(value) {
    return "$" + parseFinancialValue(value).toLocaleString("en-US", {
        maximumFractionDigits: 0
    }) + "M";
}


function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, character => {
        const entities = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        };

        return entities[character];
    });
}


// ==========================================
// 2. REMOVE DUPLICATE COMPANY RECORDS
// ==========================================

function removeDuplicates(metrics) {
    const uniqueRecords = new Map();

    metrics.forEach(record => {
        const key = `${record.company}-${record.year}`;

        // Keep the first record for each company/year.
        if (!uniqueRecords.has(key)) {
            uniqueRecords.set(key, record);
        }
    });

    return Array.from(uniqueRecords.values());
}


// ==========================================
// 3. UPDATE DASHBOARD STATISTICS
// ==========================================

function updateStatistics(metrics) {

    const companies = new Set(
        metrics.map(record => record.company)
    );

    const totalRevenue = metrics.reduce(
        (sum, record) =>
            sum + parseFinancialValue(record.revenue),
        0
    );

    const totalIncome = metrics.reduce(
        (sum, record) =>
            sum + parseFinancialValue(record.net_income),
        0
    );

    document.getElementById("companyCount").textContent =
        companies.size;

    document.getElementById("totalRevenue").textContent =
        formatBillions(totalRevenue);

    document.getElementById("totalIncome").textContent =
        formatBillions(totalIncome);

    document.getElementById("reportCount").textContent =
        metrics.length;
}


// ==========================================
// 4. CREATE FINANCIAL CHARTS
// ==========================================

function createFinancialChart(canvasId, label, metrics, field) {

    const canvas = document.getElementById(canvasId);

    if (!canvas) {
        console.error(`Chart canvas not found: ${canvasId}`);
        return null;
    }

    if (typeof Chart === "undefined") {
        console.error("Chart.js is not available.");
        return null;
    }

    const labels = metrics.map(record => record.company);

    const values = metrics.map(record =>
        parseFinancialValue(record[field])
    );

    return new Chart(canvas, {
        type: "bar",

        data: {
            labels,

            datasets: [{
                label,
                data: values,

                backgroundColor: [
                    "#20c997",
                    "#399bff",
                    "#a56cff"
                ],

                borderRadius: 7,
                borderSkipped: false
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                },

                tooltip: {
                    callbacks: {
                        label: context =>
                            "$" +
                            context.parsed.y.toLocaleString("en-US") +
                            " million"
                    }
                }
            },

            scales: {
                x: {
                    ticks: {
                        color: "#a0aaa3"
                    },

                    grid: {
                        display: false
                    }
                },

                y: {
                    beginAtZero: true,

                    ticks: {
                        color: "#a0aaa3",

                        callback: value =>
                            "$" + Number(value).toLocaleString("en-US")
                    },

                    grid: {
                        color: "rgba(255,255,255,0.07)"
                    }
                }
            }
        }
    });
}


// ==========================================
// 5. UPDATE COMPANY FINANCIAL TABLE
// ==========================================

function updateCompanyTable(metrics) {

    const tableBody = document.getElementById("companyTable");

    if (!tableBody) {
        console.error("Company table element not found.");
        return;
    }

    tableBody.innerHTML = "";

    metrics.forEach(record => {

        const row = document.createElement("tr");

        row.innerHTML = `
            <td>${escapeHTML(record.company)}</td>
            <td>${escapeHTML(record.year)}</td>
            <td>${formatMillions(record.revenue)}</td>
            <td>${formatMillions(record.net_income)}</td>
            <td>${formatMillions(record.operating_income)}</td>
        `;

        tableBody.appendChild(row);
    });
}


// ==========================================
// 6. DISPLAY ERRORS
// ==========================================

function showError(message) {

    const tableBody = document.getElementById("companyTable");

    if (tableBody) {
        tableBody.innerHTML = `
            <tr>
                <td colspan="5" class="loading-cell">
                    ${escapeHTML(message)}
                </td>
            </tr>
        `;
    }

    console.error("INVESTIQ Dashboard:", message);
}


// ==========================================
// 7. LOAD DASHBOARD DATA
// ==========================================

async function loadDashboard() {

    try {

        const response = await fetch(API_URL, {
            method: "GET",
            headers: {
                "Accept": "application/json"
            }
        });

        if (!response.ok) {
            throw new Error(`API request failed: ${response.status}`);
        }

        const data = await response.json();

        if (!data || !Array.isArray(data.metrics)) {
            throw new Error("Invalid financial data received from API.");
        }

        const metrics = removeDuplicates(data.metrics);

        if (metrics.length === 0) {
            showError("No financial records found.");
            return;
        }

        // Display financial information.
        updateStatistics(metrics);

        updateCompanyTable(metrics);

        // Destroy old charts before recreating them.
        if (revenueChartInstance) {
            revenueChartInstance.destroy();
        }

        if (incomeChartInstance) {
            incomeChartInstance.destroy();
        }

        // Generate charts independently.
        revenueChartInstance = createFinancialChart(
            "revenueChart",
            "Revenue",
            metrics,
            "revenue"
        );

        incomeChartInstance = createFinancialChart(
            "incomeChart",
            "Net Income",
            metrics,
            "net_income"
        );

        console.log("INVESTIQ dashboard loaded successfully.");
        console.log("Company records:", metrics);

    } catch (error) {

        showError(error.message || "Unable to load financial data.");

        console.error("Dashboard error:", error);
    }
}


// ==========================================
// 8. START DASHBOARD
// ==========================================

document.addEventListener("DOMContentLoaded", loadDashboard);
