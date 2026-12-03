#include <string>
#include <vector>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <limits>
#include <algorithm>
#include <iomanip>
#include <chrono>
#include <fstream>
#include <random>
#include <stdexcept>
#include <torch/torch.h>
#include <omp.h>

using namespace std;
using namespace std::chrono;


double sqrt_pi_inv = 1. / sqrt(M_PI);
double kB = 8.6173324e-11;


torch::Tensor compute_integral(int low_i, int up_i, torch::Tensor alpha,
   const std::vector<double>& energy_grid_values, const std::vector<double>& xs, torch::Tensor y,torch::Tensor y_inv){


  torch::Tensor sigma = torch::tensor(0.);



  int ii = low_i;
  double ea = energy_grid_values[ii];
  double eb = energy_grid_values[ii+1];//E_{k+1}

  torch::Tensor x = sqrt(alpha*ea); //x^2=alpha* E_k  , alpha =A/kT
  torch::Tensor a = x - y;
  torch::Tensor F0 = 0.5 * (1-erf(a));
  torch::Tensor F1 = 0.5 * sqrt_pi_inv * exp(-a*a);
  torch::Tensor F2 = 0.5 * F0 + a * F1;
  torch::Tensor F3 = (a*a + 1.) * F1;
  torch::Tensor F4 = 0.75 * F0 + a*(1.5 + a*a) * F1;
  torch::Tensor Ai = y_inv*y_inv*F2 + 2.*y_inv*F1 + F0;
  torch::Tensor Bi = y_inv*y_inv*F4 + 4.*y_inv*F3 + 6.*F2 + 4.*y*F1 + y*y*F0;
  torch::Tensor siab = (xs[ii+1] - xs[ii]) / (alpha*(eb - ea));
  sigma += Ai * (xs[ii] - siab*alpha*ea) + Bi * siab;

  torch::Tensor sibc,ds;
  double ec ;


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


void read_input2(const string filename, vector<double>& egrid, vector<double>& xs){
  ifstream file(filename.c_str(), ios::in | ios::binary);
  if (!file) throw std::runtime_error("could not open binary input table");
  size_t size = 0;
  file.read(reinterpret_cast<char*>(&size), sizeof(size));
  if (!file || size < 3 || size > 100000000) throw std::runtime_error("invalid binary table header");

  egrid.resize(size);
  xs.resize(size);
  file.read(reinterpret_cast<char*>(egrid.data()),sizeof(double)*size);
  file.read(reinterpret_cast<char*>(xs.data()),sizeof(double)*size);
  if (!file) throw std::runtime_error("truncated binary table");
}

torch::Tensor sigma1(torch::Tensor T, const std::vector<double>& energy_grid_values, const std::vector<double>& xs, std::size_t energy_index){

if (energy_index >= energy_grid_values.size()) throw std::out_of_range("energy index is outside the input table");
double E = energy_grid_values[energy_index];
double Emin = energy_grid_values[0]; // MeV


torch::Tensor alpha = 236.006/(kB*T) ; // a=(M/m)/(kB T)

const int up_i_low_energies = 2; //?????
const double  threshold = 1.; // MeV -> Given value declaration

torch::Tensor y = sqrt(alpha*E); //change of variables
torch::Tensor y_inv = 1. / y;
torch::Tensor y_low = y - 4.;
torch::Tensor E_low = y_low * y_low / alpha * y_low / abs(y_low);
torch::Tensor y_up = y + 4.;
torch::Tensor E_up = y_up * y_up / alpha ;

torch::Tensor maX=torch::max(E_low,torch::tensor(Emin));
double to_search = maX.item<double>();

int low_i = lower_bound(energy_grid_values.begin(),energy_grid_values.end(),to_search) - energy_grid_values.begin(); // function returns an iterator pointing to the next smallest number just greater than or equal to that number
    if (low_i> 0)
    --low_i;

  int up_i = low_i;
  torch::Tensor miN=torch::min(E_up,torch::tensor(threshold));
  to_search = miN.item<double>();


  while (up_i + 2 < static_cast<int>(energy_grid_values.size()) && energy_grid_values[up_i] < to_search)
    ++up_i;


 torch::Tensor sigma = torch::tensor(0.);


    if (low_i != up_i) {
      torch::Tensor xa = torch::tensor(0.) ,xb = torch::tensor(0.);
      torch::Tensor a = torch::tensor(0.);
      torch::Tensor F0a = torch::tensor(0.), F1a = torch::tensor(0.);
      torch::Tensor F0b = torch::tensor(0.), F1b = torch::tensor(0.);
      torch::Tensor H0 = torch::tensor(0.), H1 = torch::tensor(0.);

      // FIRST INTEGRAL CALCULATION

    torch::Tensor comp_E = torch::lt(E_low, Emin);
    bool is_less_E = comp_E.item<bool>();

      if (is_less_E) {
        xa = torch::tensor(0.);

    torch::Tensor comp_El = torch::gt(E_low, 0);
    bool is_larger_E = comp_El.item<bool>();

        if (is_larger_E)// might be negative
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

    torch::Tensor comp_y = torch::le(y, 4.0);
    bool is_less_or_equal_y = comp_y.item<bool>();

    //2 INTEGRAL CALCULATION

        if (is_less_or_equal_y) {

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
  if (argc != 3) {
    std::cerr << "Usage: sigma1_torch INPUT.bin ENERGY_INDEX\n";
    return 2;
  }
  try {
    std::vector<double> energies;
    std::vector<double> cross_sections;
    read_input2(argv[1], energies, cross_sections);
    const std::size_t index = std::stoull(argv[2]);
    auto options = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    torch::Tensor temperature = torch::scalar_tensor(100.0, options).set_requires_grad(true);
    torch::Tensor broadened = sigma1(temperature, energies, cross_sections, index);
    broadened.backward();
    if (!std::isfinite(broadened.item<double>()) || !std::isfinite(temperature.grad().item<double>())) {
      throw std::runtime_error("PyTorch produced a non-finite value or derivative");
    }
    std::cout << "temperature_K,energy,cross_section,d_sigma_dT\n"
              << std::setprecision(17) << temperature.item<double>() << ',' << energies.at(index) << ','
              << broadened.item<double>() << ',' << temperature.grad().item<double>() << '\n';
  } catch (const std::exception& error) {
    std::cerr << "sigma1_torch: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
