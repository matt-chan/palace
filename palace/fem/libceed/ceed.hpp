// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef PALACE_LIBCEED_CEED_HPP
#define PALACE_LIBCEED_CEED_HPP

#include <string>
#include <unordered_map>
#include <vector>
#include <ceed.h>
#include <mfem.hpp>

#define PalaceCeedCall(ceed, ...)      \
  do                                   \
  {                                    \
    int ierr_ = __VA_ARGS__;           \
    if (ierr_ != CEED_ERROR_SUCCESS)   \
    {                                  \
      const char *msg;                 \
      CeedGetErrorMessage(ceed, &msg); \
      MFEM_ABORT(msg);                 \
    }                                  \
  } while (0)

#define PalaceCeedCallBackend(...)                      \
  do                                                    \
  {                                                     \
    int ierr_ = __VA_ARGS__;                            \
    if (ierr_ != CEED_ERROR_SUCCESS)                    \
    {                                                   \
      MFEM_ABORT("libCEED encountered a fatal error!"); \
    }                                                   \
  } while (0)

#define PalaceQFunctionRelativePath(path) strstr(path, "qfunctions")

namespace palace::ceed
{

// Useful alias templates for libCEED objects specific to a specific Ceed context and
// element geometry type.
template <typename T>
using GeometryObjectMap = std::unordered_map<mfem::Geometry::Type, T>;
template <typename T>
using CeedObjectMap = std::unordered_map<Ceed, GeometryObjectMap<T>>;

// Call libCEED's CeedInit for the given resource. The specific device to use is set prior
// to this using mfem::Device. With a nonempty pc_resource, a second set of Ceed contexts is
// initialized for that resource and used for the operators assembled within a
// PreconditionerBackendScope (the multigrid preconditioner), while all other operators use
// resource. For example, the preconditioner may use a single precision GPU backend while
// the system operator of the Krylov solver and the postprocessing use double precision.
void Initialize(const char *resource, const char *jit_source_dir,
                const char *pc_resource = nullptr);

// Finalize libCEED with CeedDestroy.
void Finalize();

// Get the configured libCEED backend.
std::string Print();

// Get the libCEED backend of the preconditioner operators (the same as Print() when no
// separate preconditioner backend is configured).
std::string PrintPreconditioner();

// Whether a separate libCEED backend is configured for the preconditioner operators.
bool HasPreconditionerBackend();

// While an object of this class exists, libCEED operators are assembled with the Ceed
// contexts of the preconditioner backend (no effect without one). Construct and destroy it
// outside of OpenMP parallel regions.
class PreconditionerBackendScope
{
private:
  bool prev;

public:
  PreconditionerBackendScope();
  ~PreconditionerBackendScope();
  PreconditionerBackendScope(const PreconditionerBackendScope &) = delete;
  PreconditionerBackendScope &operator=(const PreconditionerBackendScope &) = delete;
};

// Whether the operators of the preconditioner backend can also be applied on the primary
// backend: their fallback operators, which share the quadrature data and the element
// restrictions, then use the primary backend's resource.
bool PreconditionerFallbackIsPrimary();

// While an object of this class exists, ceed::Operator applies the operators of the
// preconditioner backend through their fallback operators, thus in the precision of the
// primary backend and without another copy of their data. Only for
// PreconditionerFallbackIsPrimary(). Construct and destroy it outside of OpenMP parallel
// regions.
class PreconditionerFallbackScope
{
private:
  bool prev;

public:
  PreconditionerFallbackScope();
  ~PreconditionerFallbackScope();
  PreconditionerFallbackScope(const PreconditionerFallbackScope &) = delete;
  PreconditionerFallbackScope &operator=(const PreconditionerFallbackScope &) = delete;
};

// Initialize a CeedVector from an mfem::Vector. When init is false, expects an existing
// CeedVector of exactly the same length and only replaces its borrowed data pointer.
void InitCeedVector(const mfem::Vector &v, Ceed ceed, CeedVector *cv, bool init = true,
                    bool take_array = true);

// Preferred memory type of the Ceed backend, falling back to host memory when MFEM is not
// using a device.
CeedMemType GetUsableMemType(Ceed ceed);

// Create a line basis with one node and num_qpts points that evaluates to one everywhere,
// used to carry per-element data such as attributes at quadrature points.
void InitConstantLineBasis(Ceed ceed, CeedInt num_comp, CeedInt num_qpts, CeedBasis *basis);

// Convert an MFEM geometry type to a libCEED one.
CeedElemTopology GetCeedTopology(mfem::Geometry::Type geom);

// Convert a libCEED geometry type to an MFEM one.
mfem::Geometry::Type GetMfemTopology(CeedElemTopology geom);

// Holds libCEED object references created during operator assembly for destruction once
// the assembled operator owns them.
struct CeedAssemblyScratch
{
  Ceed ceed;
  std::vector<CeedVector> vectors;
  std::vector<CeedElemRestriction> restrictions;
  std::vector<CeedBasis> bases;

  explicit CeedAssemblyScratch(Ceed ceed_);
  CeedAssemblyScratch(const CeedAssemblyScratch &) = delete;
  CeedAssemblyScratch &operator=(const CeedAssemblyScratch &) = delete;
  ~CeedAssemblyScratch();
};

namespace internal
{

// Access the Ceed objects initialized by CeedInit for the active backend (one per OpenMP
// thread for CPU backends): those of the preconditioner backend within a
// PreconditionerBackendScope, otherwise those of the primary backend.
const std::vector<Ceed> &GetCeedObjects();

// Convenience method for number of ceeds of the active backend.
std::size_t NumCeeds();

// Whether a PreconditionerFallbackScope is active.
bool UsePreconditionerFallback();

// Access the Ceed objects of all backends, for the setup and teardown of per-context
// caches.
std::vector<Ceed> GetAllCeedObjects();

// Access the Ceed objects of the backend which initialized the given Ceed context, which
// may also be a delegate of one of them (as the Ceed of an object which a backend created
// on its delegate).
const std::vector<Ceed> &GetCeedObjectSet(Ceed ceed);

}  // namespace internal

}  // namespace palace::ceed

#endif  // PALACE_LIBCEED_CEED_HPP
