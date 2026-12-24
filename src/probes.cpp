#include <Rcpp.h>
#include "routes.h"
#include <limits>

// Test doors that hold one device route across several calls. tulpa's own
// fixtures build a new workspace per call, so the state a route carries from
// one evaluation to the next is reachable only from here.

// One likelihood route evaluated once per entry of `chains`, in order. Each of
// the `processes` predictors is an intercept, every row a unit-variance
// Gaussian of `y` around it, and chain c holds the intercepts
// 0.1 * (c + 1) * (k + 1). A failed evaluation reports its message and no
// values.
// [[Rcpp::export]]
Rcpp::List cpp_gpu_likelihood_sequence(Rcpp::NumericVector y, Rcpp::IntegerVector chains,
                                       int processes = 1) {
    const int n = y.size(), np = processes;
    if (n < 1 || np < 1 || np > 8) Rcpp::stop("invalid likelihood sequence dimensions");
    tulpagpu::ObservationPlan plan;
    plan.n = n; plan.np = np; plan.width = np;
    const std::vector<double> ones(n, 1.0);
    for (int k = 0; k < np; ++k) plan.add_design(ones.data(), 1, k, true);
    plan.offset.assign(static_cast<std::size_t>(n) * np, 0.0);
    plan.rowptr.assign(static_cast<std::size_t>(n) * np + 1, 0);
    tulpa::DeviceLikelihood kernel;
    const std::string count = std::to_string(np);
    kernel.source =
        "__device__ void tulpa_likelihood_row(const double* r,int n,int i,const double* e,"
        "const double* c,double& v,double* g,double* h) {\n"
        "    v = 0;\n"
        "    for (int k=0; k<" + count + "; ++k) {\n"
        "        const double d = r[i]-e[k];\n"
        "        v -= 0.5*c[0]*d*d; g[k] = c[0]*d;\n"
        "        for (int j=0; j<" + count + "; ++j) h[k*" + count + "+j] = j==k ? c[0] : 0.0;\n"
        "    }\n"
        "}\n";
    kernel.response.assign(y.begin(), y.end());
    kernel.constants = {1.0};
    auto route = tulpagpu::make_likelihood(plan);
    Rcpp::List out(chains.size());
    for (R_xlen_t call = 0; call < chains.size(); ++call) {
        const int count_chains = chains[call];
        if (count_chains < 1) Rcpp::stop("invalid chain count");
        std::vector<double> parameters(static_cast<std::size_t>(count_chains) * np);
        for (int c = 0; c < count_chains; ++c) for (int k = 0; k < np; ++k)
            parameters[static_cast<std::size_t>(c) * np + k] = 0.1 * (c + 1) * (k + 1);
        tulpagpu::LikelihoodResult result;
        const auto status = route->evaluate(kernel, parameters, count_chains, true, true, result);
        Rcpp::List entry = Rcpp::List::create(Rcpp::Named("error") = status.message);
        if (status) {
            entry["value"] = Rcpp::wrap(result.value);
            entry["gradient"] = Rcpp::wrap(result.gradient);
            entry["score"] = Rcpp::wrap(result.score);
            entry["curvature"] = Rcpp::wrap(result.curvature);
        }
        out[call] = entry;
    }
    return out;
}

// One sparse factor refactored with each column of `values` in turn (lower
// CSC, the pattern in `p` and `i`), then a second factor analyzed on the same
// pattern and read before any refactorization of its own.
// [[Rcpp::export]]
Rcpp::List cpp_gpu_sparse_sequence(Rcpp::IntegerVector p, Rcpp::IntegerVector i,
                                   Rcpp::NumericMatrix values) {
    const int n = p.size() - 1;
    if (n < 1 || values.nrow() != i.size() || values.ncol() < 1 || p[0] != 0 || p[n] != i.size())
        Rcpp::stop("invalid sparse sequence dimensions");
    Rcpp::LogicalVector positive(values.ncol());
    Rcpp::NumericVector logdet(values.ncol());
    Rcpp::CharacterVector errors(values.ncol());
    auto route = tulpagpu::make_sparse_factor();
    auto status = route->analyze(n, p.begin(), i.begin(), values.begin(), nullptr);
    if (!status) Rcpp::stop(status.message);
    for (int v = 0; v < values.ncol(); ++v) {
        bool ok = false;
        status = route->refactor(values.begin() + static_cast<std::size_t>(v) * i.size(), ok);
        positive[v] = ok; errors[v] = status.message;
        logdet[v] = route->log_determinant();
    }
    route.reset();
    auto fresh = tulpagpu::make_sparse_factor();
    status = fresh->analyze(n, p.begin(), i.begin(), values.begin(), nullptr);
    if (!status) Rcpp::stop(status.message);
    return Rcpp::List::create(Rcpp::Named("positive") = positive, Rcpp::Named("logdet") = logdet,
        Rcpp::Named("errors") = errors,
        Rcpp::Named("has_logdet") = fresh->has_log_determinant(),
        Rcpp::Named("fresh_logdet") = fresh->log_determinant());
}
