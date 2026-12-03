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
using namespace std;
using namespace std::chrono;

const double sqrt_pi_inv = 1. / sqrt(M_PI);
const double kB = 8.6173324e-11;


inline double dcompute_integral(int low_i, int up_i, double alpha, const std::vector<double>& energy_grid_values,
 const std::vector<double>& xs, double y,double y_inv,double e){

double sigma = 0.;
double dsigma=0;

  int ii = low_i;
  double ea = energy_grid_values[ii];//E_k
  double eb = energy_grid_values[ii+1];//E_{k+1}

  double x = sqrt(alpha*ea); //x^2=alpha* E_k  , alpha =A/kT
  double dx=sqrt(ea/e);


  double a = x - y;
  double da= dx-1;

  double derfc=-2*sqrt_pi_inv*exp(-a*a)*da;

  double F0 = 0.5 * erfc(a);
  double dF0 = 0.5 * derfc;

  double F1 = 0.5 * sqrt_pi_inv * exp(-a*a);
  double dF1 = 0.5 * sqrt_pi_inv * exp(-a*a)*(-2*a)*da*dx;


  double F2 = 0.5 * F0 + a * F1;
  double dF2 = 0.5 * dF0 + da * F1*dx+ a * dF1;


  double F3 = (a*a + 1.) * F1;
  double dF3 = 2*a*da*dx  * F1 + (a*a + 1.) * dF1;

  double F4 = 0.75 * F0 + (1.5*a + a*a*a) * F1;
  double dF4 = 0.75 * dF0 + a*(1.5 + a*a) * dF1 + (1.5*da*dx + 3*da*a*a) * F1;



  double Ai = y_inv*y_inv*F2 + 2.*y_inv*F1 + F0;
  double dAi=-2*y_inv*y_inv*y_inv*F2 + y_inv*y_inv*dF2 -2. * y_inv * y_inv * F1 + 2.*y_inv*dF1 +dF0;

  double Bi = y_inv*y_inv*F4 + 4.*y_inv*F3 + 6.*F2 + 4.*y*F1 + y*y*F0;
  double dBi = -2.0*y_inv*y_inv*y_inv*F4 + y_inv*y_inv*dF4 - 4.*y_inv*y_inv*F3 + 4.*y_inv*dF3 + 6.*dF2 + 4.*F1 + 4.*y*dF1 + 2*y*F0 + y*y*dF0;

  double siab = (xs[ii+1] - xs[ii]) / (alpha*(eb - ea));
  double dsiab= -2 * e * (xs[ii+1] - xs[ii]) * y_inv * y_inv * y_inv/(eb-ea);

  sigma += Ai * (xs[ii] - siab*alpha*ea) + Bi * siab;
  dsigma += dAi * (xs[ii] - siab*alpha*ea) + dBi*siab +Bi*dsiab -Ai*y_inv*ea*(1/e)*(y_inv*dsiab+2*siab); //????
 // cout<<"dsigma="<<dsigma<<endl;
  double ec,sibc,ds, dsibc,dds;

  for (ii=low_i;ii<up_i-1;++ii) {

    ea = energy_grid_values[ii];
    eb = energy_grid_values[ii+1];
    ec = energy_grid_values[ii+2];

  x = sqrt(alpha*eb); //x^2=alpha* E_k  , alpha =A/kT
  dx=sqrt(eb/e);

   a = x - y;
   da= dx-1;

  derfc=-2*sqrt_pi_inv*exp(-a*a)*da;

   F0 = 0.5 * erfc(a);
   dF0 = 0.5 * derfc;

   F1 = 0.5 * sqrt_pi_inv * exp(-a*a);
   dF1 = 0.5 * sqrt_pi_inv * exp(-a*a)*(-2*a)*da;


   F2 = 0.5 * F0 + a * F1;
   dF2 = 0.5 * dF0 + da * F1 + a*dF1;


   F3 = (a*a + 1.) * F1;
   dF3 = 2*a*da  * F1 + (a*a + 1.) * dF1;

   F4 = 0.75 * F0 + a*(1.5 + a*a) * F1;

   dF4 = 0.75 * dF0 + a*(1.5 + a*a) * dF1 + (1.5*da + 3*da*a*a) * F1;

   Ai = y_inv*y_inv*F2 + 2.*y_inv*F1 + F0;
   dAi=-2*y_inv*y_inv*y_inv*F2+y_inv*y_inv*dF2 -2.*y_inv*y_inv*F1+2.*y_inv*dF1 +dF0;

   Bi = y_inv*y_inv*F4 + 4.*y_inv*F3 + 6.*F2 + 4.*y*F1 + y*y*F0;
   dBi = -2.0*y_inv*y_inv*y_inv*F4 + y_inv*y_inv*dF4 - 4.*y_inv*y_inv*F3 + 4.*y_inv*dF3 + 6.*dF2 + 4.*F1 + 4.*y*dF1 + 2*y*F0 + y*y*dF0;


    siab = (xs[ii+1] - xs[ii]) / (alpha*(eb - ea));
    dsiab= -2 * e * (xs[ii+1] - xs[ii])*y_inv*y_inv*y_inv/(eb-ea);

    sibc = (xs[ii+2] - xs[ii+1]) / (alpha*(ec - eb));
    dsibc= -2 * e * (xs[ii+2] - xs[ii+1])*y_inv*y_inv*y_inv/(ec-eb);

    ds = sibc - siab;
    dds = dsibc - dsiab;


    sigma += ds * (Bi - Ai * alpha * eb);
    dsigma+=dds*(Bi - Ai * alpha * eb) +ds*(dBi-(eb/e)*y*(dAi*y+2*Ai));

  }

  ii = up_i - 1;

  eb = energy_grid_values[ii+1];
  ec = energy_grid_values[ii+2];

  x = sqrt(alpha*eb); //x^2=alpha* E_k  , alpha =A/kT
    dx=sqrt(eb/e);

   a = x - y;
   da= dx-1;

   derfc=-2*sqrt_pi_inv*exp(-a*a)*da;

   F0 = 0.5 * erfc(a);
   dF0 = 0.5 * derfc;

   F1 = 0.5 * sqrt_pi_inv * exp(-a*a);
   dF1 = 0.5 * sqrt_pi_inv * exp(-a*a)*(-2*a)*da;


   F2 = 0.5 * F0 + a * F1;
   dF2 = 0.5 * dF0 + da * F1+a*dF1;


   F3 = (a*a + 1.) * F1;
   dF3 = 2*a*da  * F1+(a*a + 1.) * dF1;

   F4 = 0.75 * F0 + a*(1.5 + a*a) * F1;
   dF4 = 0.75 * dF0 + a*(1.5 + a*a) * dF1+(1.5*da + 3*da*a*a) * F1;

   Ai = y_inv*y_inv*F2 + 2.*y_inv*F1 + F0;
   dAi=-2*y_inv*y_inv*y_inv*F2+y_inv*y_inv*dF2 -2.*y_inv*y_inv*F1+2.*y_inv*dF1 +dF0;

   Bi = y_inv*y_inv*F4 + 4.*y_inv*F3 + 6.*F2 + 4.*y*F1 + y*y*F0;
   dBi = -2.0*y_inv*y_inv*y_inv*F4+y_inv*y_inv*dF4 - 4.*y_inv*y_inv*F3+4.*y_inv*dF3+6.*dF2 + 4.*F1+4.*y*dF1 + 2*y*F0+y*y*dF0;



  sibc = (xs[ii+2] - xs[ii+1]) / (alpha*(ec - eb));

  dsibc= -2 * e * (xs[ii+2] - xs[ii+1])*y_inv*y_inv*y_inv/(ec-eb);

  sigma -= Ai * (xs[ii] - sibc*alpha*eb) + Bi * sibc;
  dsigma -=   dBi * sibc+Bi * dsibc+dAi*(xs[ii] - sibc*alpha*eb)-Ai*dsibc*y*eb*(y-2)/e;

  return dsigma;
}


double dsigma1(double E,double T,std::vector<double> const &xs, std::vector<double> const &energy_grid_values){
  double e=E;
  const double Emin = energy_grid_values[0]; // MeV
  const double alpha = 236.006/(kB*T) ; // a=(M/m)/(kB T)
  const int up_i_low_energies = 2; //?????
  const double threshold = 192.; // MeV -> Given value declaration
  double derfc;

  double y = sqrt(alpha*E); //change of variables
  double y_inv = 1. / y;


  double y_low = y - 100.;
  double E_low = y_low * y_low / alpha * y_low / abs(y_low);

  double y_up = y + 100.;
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
double dsigma = 0.;

    if (low_i != up_i) {
      double xa = 0., xb = 0.;
      double a = 0.;
      double F0a = 0., F1a = 0.;
      double F0b = 0., F1b = 0.;
      double H0 = 0., H1 = 0.;

      double dxa = 0., dxb = 0.;
      double da = 0.;
      double dF0a = 0., dF1a = 0.;
      double dF0b = 0., dF1b = 0.;
      double dH0 = 0., dH1 = 0.;


      // FIRST INTEGRAL CALCULATION

      if (E_low < Emin) {
        xa = 0.;
        dxa = 0.;

        if (E_low > 0.){

        xa = sqrt(alpha*E_low);
        dxa=sqrt(E_low/E);}

        a = xa - y; //a=z in notes
        da=dxa-1;
        derfc=-2*sqrt_pi_inv*exp(-a*a)*da;


        F0a = 0.5 * (erfc(a));
        dF0a = 0.5 * derfc;

        F1a = 0.5 * sqrt_pi_inv * exp(-a*a);
        dF1a = 0.5 * sqrt_pi_inv * exp(-a*a)*(-2*a)*da;

        xb = sqrt(alpha*Emin);
        dxb=sqrt(Emin/E);


        a = xb - y;
        da=dxb-1;
        derfc=-2*sqrt_pi_inv*exp(-a*a)*da;

        F0b = 0.5 * (erfc(a));
        dF0b = 0.5 * derfc;

        F1b = 0.5 * sqrt_pi_inv * exp(-a*a);
        dF1b = 0.5 * sqrt_pi_inv * exp(-a*a)*(-2*a)*da;

        H0 = F0a - F0b;
        dH0 = dF0a - dF0b;

        H1 = F1a - F1b;
        dH1 = dF1a - dF1b;




        sigma += xb * xs[0] * (y_inv*y_inv*H1 + y_inv*H0);
        //dsigma+=dxb*xs[0]*(y_inv*y_inv*H1 + y_inv*H0) + xb * xs[0] * (dH1*y_inv*y_inv-2*H1*y_inv*y_inv*y_inv+ dH0 * y_inv- H0*y_inv*y_inv);

      dsigma =dxb*xs[0]*(y_inv*y_inv*H1 + y_inv*H0) + xb * xs[0] * (dH1*y_inv*y_inv-2*H1*y_inv*y_inv*y_inv+dH0 * y_inv - H0*y_inv*y_inv);
        low_i = 0;
      }

      dsigma += dcompute_integral(
          low_i,
          up_i,
          alpha,
          energy_grid_values,
          xs,
          y,
          y_inv,
          e
          );


      // SECOND INTEGRAL CALCULATION
        if (y <= 100.) {

          y = -y;
	        y_inv = -y_inv;

          a = -y;
          da=-1;

          F0a = 0.5 * (erfc(a));
          derfc = -2.0 * sqrt_pi_inv * exp(-a * a) * da;
          dF0a = 0.5 * derfc;

          F1a = 0.5 * sqrt_pi_inv * exp(-a*a);
          dF1a = 0.5 * sqrt_pi_inv * exp(-a*a)*(-2*a)*da;


          xb = sqrt(alpha*Emin);
          dxb=sqrt(Emin/E);

          a = xb - y;
          da=dxb-1;

          F0b = 0.5 * (erfc(a));
          derfc = -2.0 * sqrt_pi_inv * exp(-a * a) * da;
          dF0b = 0.5 * derfc;

          F1b = 0.5 * sqrt_pi_inv * exp(-a*a);
          dF1b = 0.5 * sqrt_pi_inv * exp(-a*a)*(-2*a)*da;

          H0 = F0a - F0b ;
          dH0 = dF0a - dF0b;

          H1 = F1a - F1b;
          dH1 = dF1a - dF1b;

          sigma -= xb * xs[0] * (y_inv*y_inv*H1 + y_inv*H0);
          dsigma-=dxb*xs[0]*(y_inv*y_inv*H1 + y_inv*H0)+xb*xs[0]*(dH1*y_inv*y_inv-2*H1*y_inv*y_inv*y_inv+ dH0*y_inv- H0*y_inv*y_inv);

        dsigma -= dcompute_integral(
            0,
            up_i_low_energies,
            alpha,
            energy_grid_values,
            xs,
            y,
            y_inv,e
            );

            }

    }

return dsigma;
}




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


double sigma1(double E,double T, std::vector<double> const &xs, std::vector<double> const &energy_grid_values){



  const double Emin = energy_grid_values[0]; // MeV
  const double alpha = 236.006/(kB*T) ; // a=(M/m)/(kB T)
  const int up_i_low_energies = std::min(192, static_cast<int>(energy_grid_values.size()) - 2); //?????
  const double threshold = 1.; // MeV -> Given value declaration
  double y = sqrt(alpha*E); //change of variables
  double y_inv = 1. / y;
  double y_up = y + 100.;
  double E_up = y_up * y_up / alpha ;

  double y_low = y - 100.;
  double E_low = y_low * y_low / alpha * y_low / abs(y_low);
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
        if (y <= 100.) {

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

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "Usage: sigma1_ad INPUT.bin TEMPERATURE_K OUTPUT_PREFIX\n";
    return 2;
  }
  try {
    const double temperature = std::stod(argv[2]);
    if (!std::isfinite(temperature) || temperature <= 0.001) {
      throw std::invalid_argument("temperature must be finite and greater than the finite-difference step");
    }
    std::vector<double> xs;
    std::vector<double> energies;
    read_input2(argv[1], energies, xs);
    if (energies.size() != xs.size() || !std::all_of(energies.begin(), energies.end(), [](double value) { return std::isfinite(value) && value > 0.0; }) ||
        !std::all_of(xs.begin(), xs.end(), [](double value) { return std::isfinite(value); }) ||
        !std::is_sorted(energies.begin(), energies.end()) ||
        std::adjacent_find(energies.begin(), energies.end()) != energies.end()) {
      throw std::runtime_error("table must contain matching, strictly increasing energy and cross-section arrays");
    }
    const std::string prefix = argv[3];
    std::ofstream output(prefix + ".csv");
    if (!output) throw std::runtime_error("could not open output file");
    const double step = 0.001;
    output << "energy,cross_section,d_sigma_dT_analytic,d_sigma_dT_central_difference\n";
    output << std::setprecision(17);
    for (double energy : energies) {
      const double derivative_y = dsigma1(energy, temperature, xs, energies);
      const double y = std::sqrt(236.006 * energy / (kB * temperature));
      const double derivative_temperature = -236.006 * energy / (2.0 * y * kB * temperature * temperature) * derivative_y;
      const double finite_difference = (sigma1(energy, temperature + step, xs, energies) -
                                        sigma1(energy, temperature - step, xs, energies)) / (2.0 * step);
      const double broadened = sigma1(energy, temperature, xs, energies);
      if (!std::isfinite(broadened) || !std::isfinite(derivative_temperature) ||
          !std::isfinite(finite_difference)) {
        throw std::runtime_error("non-finite result at energy " + std::to_string(energy));
      }
      output << energy << ',' << broadened << ',' << derivative_temperature << ','
             << finite_difference << '\n';
    }
    if (!output) throw std::runtime_error("failed while writing output");
  } catch (const std::exception& error) {
    std::cerr << "sigma1_ad: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
