#include <string>
#include <vector>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <limits>
#include <iomanip>
#include <chrono>
#include <fstream>
#include <random>
#include <stdexcept>

#include <omp.h>

using namespace std;
using namespace std::chrono;

const double sqrt_pi_inv = 1. / sqrt(M_PI);
const double kB = 8.6173324e-11;

inline double compute_integral(int low_i, int up_i, double alpha, const std::vector<double>& energy_grid_values, const std::vector<double>& xs, double y,double y_inv){
  double sigma = 0.;
  int ii = low_i;
  double ea = energy_grid_values[ii];//E_k
  double eb = energy_grid_values[ii+1];//E_{k+1}
  double x = sqrt(alpha*ea); //x^2=alpha* E_k  , alpha =A/kT
  double a = x - y;
  double F0 = 0.5 * (1-erf(a));
  double F1 = 0.5 * sqrt_pi_inv * exp(-a*a);
  double F2 = 0.5 * F0 + a * F1;
  double F3 = (a*a + 1.) * F1;
  double F4 = 0.75 * F0 + a*(1.5 + a*a) * F1;
  double Ai = y_inv*y_inv*F2 + 2.*y_inv*F1 + F0;
  double Bi = y_inv*y_inv*F4 + 4.*y_inv*F3 + 6.*F2 + 4.*y*F1 + y*y*F0;
  double siab = (xs[ii+1] - xs[ii]) / (alpha*(eb - ea));
  sigma += Ai * (xs[ii] - siab*alpha*ea) + Bi * siab;

  double ec,sibc,ds;
//#pragma omp simd reduction(+:sigma) private(ea,eb,ec,siab,sibc,ds,x,a,F0,F1,F2,F3,F4,Ai,Bi)
//#pragma clang loop vectorize(enable)
  for (ii=low_i;ii<up_i-1;++ii) {
    ea = energy_grid_values[ii];
    eb = energy_grid_values[ii+1];
    ec = energy_grid_values[ii+2];

    x = sqrt(alpha*eb);
    a = x - y;
    F0 = 0.5 * (1-erf(a));
    F1 = 0.5 * sqrt_pi_inv * exp(-a*a);
    F2 = 0.5 * F0 + a * F1;
    F3 = (a*a + 1.) * F1;
    F4 = 0.75 * F0 + a*(1.5 + a*a) * F1;
    Ai = y_inv*y_inv*F2 + 2.*y_inv*F1 + F0;
    Bi = y_inv*y_inv*F4 + 4.*y_inv*F3 + 6.*F2 + 4.*y*F1 + y*y*F0;

    siab = (xs[ii+1] - xs[ii]) / (alpha*(eb - ea));
    sibc = (xs[ii+2] - xs[ii+1]) / (alpha*(ec - eb));
    ds = sibc - siab;

    sigma += ds * (Bi - Ai * alpha * eb);
  }

  ii = up_i - 1;

  eb = energy_grid_values[ii+1];
  ec = energy_grid_values[ii+2];

  x = sqrt(alpha*eb);
  a = x - y;
  F0 = 0.5 * (1-erf(a));
  F1 = 0.5 * sqrt_pi_inv * exp(-a*a);
  F2 = 0.5 * F0 + a * F1;
  F3 = (a*a + 1.) * F1;
  F4 = 0.75 * F0 + a*(1.5 + a*a) * F1;
  Ai = y_inv*y_inv*F2 + 2.*y_inv*F1 + F0;
  Bi = y_inv*y_inv*F4 + 4.*y_inv*F3 + 6.*F2 + 4.*y*F1 + y*y*F0;

  sibc = (xs[ii+2] - xs[ii+1]) / (alpha*(ec - eb));
  sigma -= Ai * (xs[ii] - sibc*alpha*eb) + Bi * sibc;

  return sigma;
}

void read_input(const string& filename, vector<double>& egrid, vector<double>& xs){
  ifstream file(filename.c_str());
  if (!file.is_open()) {
    std::string message = "file " + filename + " is missing";
    throw std::runtime_error(message);
  }
  int size;
  double E, xs_value;
  file >> size;
  egrid.reserve(size);
  xs.reserve(size);

  for (int i=0;i<size;++i) {
    file >> E >> xs_value;
    egrid.push_back(E);
    xs.push_back(xs_value);
  }

  file.close();
}

void write_binary_output(const string& filename, const vector<double>& egrid, const vector<double>& xs){
  auto size = egrid.size();
  ofstream file(filename.c_str(), ios::out | ios::binary);
  file.write(reinterpret_cast<const char*>(&size),sizeof(size));
  file.write(reinterpret_cast<const char*>(egrid.data()),sizeof(double)*size);
  file.write(reinterpret_cast<const char*>(xs.data()),sizeof(double)*size);

  file.close();
}

void read_input2(const string filename, vector<double>& egrid, vector<double>& xs){
  ifstream file(filename.c_str(), ios::in | ios::binary);
  if (!file.is_open()) {
    std::string message = "file " + filename + " is missing";
    throw std::runtime_error(message);
  }

  size_t size;
  file.read(reinterpret_cast<char*>(&size), sizeof(size));
  if (!file || size < 3 || size > 100000000) throw std::runtime_error("invalid binary table header");

  egrid.resize(size);
  xs.resize(size);
  file.read(reinterpret_cast<char*>(egrid.data()),sizeof(double)*size);
  file.read(reinterpret_cast<char*>(xs.data()),sizeof(double)*size);
  if (!file) throw std::runtime_error("truncated binary table");
}



double sigma1(double E,double T,std::vector<double> const &xs, std::vector<double> const &energy_grid_values){

  const double Emin = energy_grid_values[0]; // MeV
  const double alpha = 236.006/(kB*T) ; // a=(M/m)/(kB T)
  const int up_i_low_energies = 2; //?????
  const double threshold = 1.; // MeV -> Given value declaration


  double y = sqrt(alpha*E); //change of variables
  double y_inv = 1. / y;


  double y_low = y - 4.;
  double E_low = y_low * y_low / alpha * y_low / abs(y_low);

  double y_up = y + 4.;
  double E_up = y_up * y_up / alpha ;

  double to_search = max(Emin,E_low);
  int low_i = lower_bound(energy_grid_values.begin(),energy_grid_values.end(),to_search) - energy_grid_values.begin(); // function returns an iterator pointing to the next smallest number just greater than or equal to that number
    if (low_i > 0)
    --low_i;

  int up_i = low_i;
  to_search = min(threshold,E_up);

  while (up_i + 2 < static_cast<int>(energy_grid_values.size()) && energy_grid_values[up_i] < to_search)
    ++up_i;

 double sigma = 0.;
    if (low_i != up_i) {
      double xa = 0., xb = 0.;
      double a = 0.;
      double F0a = 0., F1a = 0.;
      double F0b = 0., F1b = 0.;
      double H0 = 0., H1 = 0.;

      // FIRST INTEGRAL CALCULATION

      if (E_low < Emin) {
        xa = 0.;

        if (E_low > 0.)// might be negative
          xa = sqrt(alpha*E_low);

        a = xa - y; //a=z in notes
        F0a = 0.5 * (1-erf(a));
        F1a = 0.5 * sqrt_pi_inv * exp(-a*a);
        xb = sqrt(alpha*Emin);
        a = xb - y;
        F0b = 0.5 * (1-erf(a));
        F1b = 0.5 * sqrt_pi_inv * exp(-a*a);
        H0 = F0a - F0b;
        H1 = F1a - F1b;
        sigma += xb * xs[0] * (y_inv*y_inv*H1 + y_inv*H0);
        low_i = 0;
      }

      sigma += compute_integral(
          low_i,
          up_i,
          alpha,
          energy_grid_values,
          xs,
          y,
          y_inv
          );

      // SECOND INTEGRAL CALCULATION
        if (y <= 4.) {

          y = -y;
	        y_inv = -y_inv;
          a = -y;
          F0a = 0.5 * (1-erf(a));
          F1a = 0.5 * sqrt_pi_inv * exp(-a*a);
          xb = sqrt(alpha*Emin);
          a = xb - y;
          F0b = 0.5 * (1-erf(a));
          F1b = 0.5 * sqrt_pi_inv * exp(-a*a);
          H0 = F0a - F0b ;
          H1 = F1a - F1b;
          sigma -= xb * xs[0] * (y_inv*y_inv*H1 + y_inv*H0);

        sigma -= compute_integral(
            0,
            up_i_low_energies,
            alpha,
            energy_grid_values,
            xs,
            y,
            y_inv
            );
            }
    }
return sigma;
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "Usage: sigma1_table INPUT.bin TEMPERATURE_K OUTPUT.csv\n";
    return 2;
  }
  try {
    const double temperature = std::stod(argv[2]);
    if (!std::isfinite(temperature) || temperature <= 0.0) {
      throw std::invalid_argument("temperature must be finite and positive");
    }
    std::vector<double> energies;
    std::vector<double> cross_sections;
    read_input2(argv[1], energies, cross_sections);
    if (energies.size() < 4 || energies.size() != cross_sections.size() ||
        !std::isfinite(energies.front()) || energies.front() <= 0.0 ||
        !std::all_of(energies.begin(), energies.end(), [](double value) { return std::isfinite(value) && value > 0.0; }) ||
        !std::all_of(cross_sections.begin(), cross_sections.end(), [](double value) { return std::isfinite(value); }) ||
        !std::is_sorted(energies.begin(), energies.end()) ||
        std::adjacent_find(energies.begin(), energies.end()) != energies.end()) {
      throw std::runtime_error("table must contain matching, strictly increasing energy and cross-section arrays");
    }
    std::ofstream output(argv[3]);
    if (!output) throw std::runtime_error("could not open output file");
    output << "energy,cross_section\n" << std::setprecision(17);
    for (double energy : energies) {
      const double broadened = sigma1(energy, temperature, cross_sections, energies);
      if (!std::isfinite(broadened)) {
        throw std::runtime_error("broadened cross-section is not finite at energy " + std::to_string(energy));
      }
      output << energy << ',' << broadened << '\n';
    }
    if (!output) throw std::runtime_error("failed while writing output");
  } catch (const std::exception& error) {
    std::cerr << "sigma1_table: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
